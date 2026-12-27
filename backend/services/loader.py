"""Cached access to models, reports and database queries used by the API."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from src.data.db import read_sql
from src.models.common import load_artifact
from src.rag.assistant import SupplyChainAssistant
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("api.loader")


@lru_cache(maxsize=1)
def delay_bundle() -> dict:
    return load_artifact("shipment_delay")


@lru_cache(maxsize=1)
def delay_regressor() -> dict:
    return load_artifact("shipment_delay_regressor")


@lru_cache(maxsize=1)
def assistant() -> SupplyChainAssistant:
    return SupplyChainAssistant()


@lru_cache(maxsize=1)
def reports() -> dict[str, dict]:
    out = {}
    for p in settings.reports_dir.glob("*.json"):
        if p.name.startswith("_"):
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            out[p.stem] = data
    return out


def inventory_risk() -> pd.DataFrame:
    return pd.read_csv(settings.models_dir / "inventory_risk.csv")


def supplier_risk_latest() -> pd.DataFrame:
    return pd.read_csv(settings.models_dir / "supplier_risk_latest.csv")


def kpis() -> dict:
    row = read_sql("""
        SELECT COUNT(*) AS shipments, COUNT(DISTINCT order_id) AS orders,
               AVG(is_late) AS late_rate, SUM(is_late) AS late_shipments,
               AVG(delay_days) AS avg_delay_days, SUM(sales) AS total_sales,
               SUM(profit) AS total_profit
        FROM shipments
    """).iloc[0]
    sup = read_sql("SELECT risk_category, COUNT(*) n FROM risk_scores WHERE entity_type='supplier' GROUP BY 1")
    alerts = read_sql("SELECT severity, COUNT(*) n FROM alerts GROUP BY 1")
    inv = inventory_risk()
    return {
        "shipments": int(row["shipments"]),
        "orders": int(row["orders"]),
        "late_rate": round(float(row["late_rate"]), 4),
        "late_shipments": int(row["late_shipments"]),
        "avg_delay_days": round(float(row["avg_delay_days"]), 3),
        "total_sales": round(float(row["total_sales"]), 2),
        "total_profit": round(float(row["total_profit"]), 2),
        "supplier_risk_mix": {r.risk_category: int(r.n) for r in sup.itertuples()},
        "alerts": {r.severity: int(r.n) for r in alerts.itertuples()},
        "critical_products": int(((inv["stockout_probability"] >= 0.35) |
                                  (inv.get("coverage_below_lead_time", 0) == 1)).sum()),
        "high_risk_suppliers": int(sum(n for c, n in
                                      {r.risk_category: int(r.n) for r in sup.itertuples()}.items()
                                      if c in ("high", "critical"))),
    }


def risk_trend(months: int = 12) -> list[dict]:
    df = read_sql("""
        SELECT substr(month, 1, 7) AS month, AVG(on_time_rate) AS on_time_rate,
               AVG(defect_rate) AS defect_rate, AVG(lead_time_std_days) AS lead_time_std,
               AVG(disruption_next_month) AS disruption_rate, COUNT(*) AS observations
        FROM supplier_monthly GROUP BY 1 ORDER BY 1
    """)
    return df.tail(months).round(4).to_dict("records")
