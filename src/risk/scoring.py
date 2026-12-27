"""Unified risk scoring engine.

Three signals are combined per entity:
  supplier  - calibrated probability of a supplier disruption next month (Module 1 model)
  shipment  - mean predicted delay probability for the entity's shipments (Module 2 model)
  inventory - stockout probability for the entity's products (Module 3 forecast)

The components are model probabilities. Their weighted sum is a **heuristic index**
(0-1), not a probability, and is labelled as such wherever it is stored or shown.
Risk categories come from business thresholds in the settings, not from the model.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("risk")

COMPONENT_TYPES = {
    "supplier": "calibrated_model_probability",
    "shipment": "model_probability",
    "inventory": "model_probability_normal_approximation",
}


def categorise(score: float) -> str:
    t = settings.risk_thresholds
    if score >= t["high"]:
        return "critical"
    if score >= t["medium"]:
        return "high"
    if score >= t["low"]:
        return "medium"
    return "low"


def combine(supplier: float | None, shipment: float | None, inventory: float | None) -> tuple[float, dict]:
    """Weighted index over the components that actually exist for this entity.

    Missing components are re-normalised away instead of being scored as zero:
    a supplier whose category has no recent shipments should not look safer just
    because a signal is absent.
    """
    w = settings.risk_weights
    values = {"supplier": supplier, "shipment": shipment, "inventory": inventory}
    available = {k: v for k, v in values.items() if v is not None and not pd.isna(v)}
    total_w = sum(w[k] for k in available) or 1.0
    score = sum(w[k] * float(v) for k, v in available.items()) / total_w
    components = {
        k: ({"value": round(float(v), 4), "weight": w[k], "type": COMPONENT_TYPES[k]}
            if v is not None and not pd.isna(v) else {"value": None, "weight": w[k], "type": "unavailable",
                                                      "note": "no records for this entity's category"})
        for k, v in values.items()
    }
    components["combined_type"] = "weighted_heuristic_index (not a probability)"
    components["weights_renormalised_over_available"] = sorted(available)
    components["thresholds"] = settings.risk_thresholds
    return round(float(score), 4), components


def _read_csv(path, columns=None) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        log.warning("missing artifact %s - run the training scripts first", path)
        return pd.DataFrame(columns=columns or [])


def supplier_risk_table() -> pd.DataFrame:
    return _read_csv(settings.models_dir / "supplier_risk_latest.csv",
                     ["supplier_id", "risk_probability", "category", "tier"])


def inventory_risk_table() -> pd.DataFrame:
    return _read_csv(settings.models_dir / "inventory_risk.csv",
                     ["product_card_id", "category", "stockout_probability"])


def shipment_risk_table(days: int = 365) -> pd.DataFrame:
    """Score recent shipments with the deployed delay model.

    If the model artifact cannot be loaded in this environment (for example a scikit-learn
    version mismatch on a hosting platform), the committed precomputed scores are used instead so
    the dashboard still renders real, previously computed values.
    """
    from src.data.db import read_sql
    from src.features.shipment_features import make_features
    from src.models.common import load_artifact

    cached = settings.models_dir / "shipment_recent_scored.csv"
    try:
        bundle = load_artifact("shipment_delay")
    except Exception as exc:
        log.warning("delay model unavailable (%s) - using committed scores", exc)
        return pd.read_csv(cached) if cached.exists() else pd.DataFrame()
    since = (pd.Timestamp("2018-01-31") - pd.Timedelta(days=days)).date().isoformat()
    df = read_sql(f"""
        SELECT s.shipment_id, s.product_card_id, s.category, s.market, s.shipping_mode, s.region,
               s.department, s.quantity, s.unit_price, s.discount_rate, s.days_scheduled,
               s.order_date, s.is_late, o.item_count AS item_count
        FROM shipments s JOIN orders o ON o.order_id = s.order_id
        WHERE s.order_date >= '{since}'
    """)
    if df.empty:
        return df
    X = make_features(df, bundle["priors"])
    df["delay_probability"] = bundle["model"].predict_proba(X)[:, 1]
    df["predicted_late"] = (df["delay_probability"] >= bundle["operating_threshold"]).astype(int)
    try:  # keep the committed fallback fresh; harmless if the filesystem is read-only
        df.to_csv(cached, index=False)
    except Exception:
        pass
    return df


def build_entity_scores() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sup = supplier_risk_table()
    inv = inventory_risk_table()
    ship = shipment_risk_table()

    ship_by_cat = ship.groupby("category")["delay_probability"].mean() if not ship.empty else pd.Series(dtype=float)
    ship_by_prod = ship.groupby("product_card_id")["delay_probability"].mean() if not ship.empty else pd.Series(dtype=float)
    inv_by_cat = inv.groupby("category")["stockout_probability"].mean() if not inv.empty else pd.Series(dtype=float)
    sup_by_cat = sup.groupby("category")["risk_probability"].mean() if not sup.empty else pd.Series(dtype=float)

    sup_rows = []
    for r in sup.itertuples(index=False):
        s_comp = float(r.risk_probability)
        sh_comp = float(ship_by_cat[r.category]) if r.category in ship_by_cat.index else None
        inv_comp = float(inv_by_cat[r.category]) if r.category in inv_by_cat.index else None
        score, comps = combine(s_comp, sh_comp, inv_comp)
        sup_rows.append({"entity_type": "supplier", "entity_id": r.supplier_id, "combined_score": score,
                         "supplier_component": s_comp,
                         "shipment_component": sh_comp if sh_comp is not None else float("nan"),
                         "inventory_component": inv_comp if inv_comp is not None else float("nan"),
                         "risk_category": categorise(score),
                         "components": comps})
    suppliers = pd.DataFrame(sup_rows)

    prod_rows = []
    for r in inv.itertuples(index=False):
        pid = int(r.product_card_id)
        inv_comp = float(r.stockout_probability)
        sh_comp = float(ship_by_prod[pid]) if pid in ship_by_prod.index else None
        sup_comp = float(sup_by_cat[r.category]) if r.category in sup_by_cat.index else None
        score, comps = combine(sup_comp, sh_comp, inv_comp)
        prod_rows.append({"entity_type": "product", "entity_id": str(pid), "combined_score": score,
                          "supplier_component": sup_comp if sup_comp is not None else float("nan"),
                          "shipment_component": sh_comp if sh_comp is not None else float("nan"),
                          "inventory_component": inv_comp, "risk_category": categorise(score),
                          "components": comps})
    products = pd.DataFrame(prod_rows)
    log.info("entity scores: %s suppliers, %s products", len(suppliers), len(products))
    return suppliers, products, ship


def build_alerts(suppliers: pd.DataFrame, products: pd.DataFrame, shipments: pd.DataFrame) -> list[dict]:
    alerts: list[dict] = []
    for r in suppliers[suppliers["risk_category"].isin(["high", "critical"])].itertuples(index=False):
        alerts.append({
            "alert_type": "supplier_risk", "severity": r.risk_category, "entity_type": "supplier",
            "entity_id": r.entity_id,
            "message": (f"Supplier {r.entity_id} risk index {r.combined_score:.2f} "
                        f"(disruption probability {r.supplier_component:.2f})"),
            "details": {"combined_score": r.combined_score, "components": r.components},
        })
    for r in products[products["risk_category"].isin(["high", "critical"])].itertuples(index=False):
        alerts.append({
            "alert_type": "inventory_risk", "severity": r.risk_category, "entity_type": "product",
            "entity_id": r.entity_id,
            "message": (f"Product {r.entity_id} risk index {r.combined_score:.2f} "
                        f"(stockout probability {r.inventory_component:.2f})"),
            "details": {"combined_score": r.combined_score, "components": r.components},
        })
    if not shipments.empty:
        flagged = shipments[shipments["predicted_late"] == 1]
        for cat, g in flagged.groupby("category"):
            if len(g) >= 25:
                alerts.append({
                    "alert_type": "shipment_delay_cluster", "severity": "high" if len(g) > 100 else "medium",
                    "entity_type": "category", "entity_id": str(cat),
                    "message": f"{len(g)} shipments in {cat} are predicted late in the last 120 days",
                    "details": {"count": int(len(g)), "mean_probability": round(float(g['delay_probability'].mean()), 4)},
                })
    log.info("alerts generated: %s", len(alerts))
    return alerts
