"""Labelled synthetic data for the parts DataCo does not contain.

Why this file exists (documented in docs/DATA_AUDIT.md):
the public DataCo dataset has no supplier identifier, no inventory levels, no
unit purchase cost and no supplier lead times, so supplier risk, inventory
state and supplier capacity cannot be learned from it.

Generative process (deterministic under SEED):

1. 60 suppliers across the real product categories, each with a latent
   reliability ``u_i ~ Beta(6, 2.4)`` (mean ~0.71) and a latent fragility
   ``g_i ~ N(0, 0.6)`` that is NOT observable in the feature set. ``g_i`` is
   what makes the prediction problem non-trivial: no model can recover it.
2. For each of 36 months we draw observable performance metrics around
   ``u_i`` with seasonality, drift and noise.
3. ``disruption_next_month`` is sampled from a logistic model of the
   *observable* month-t metrics plus ``g_i``:

       logit = -2.35
               + 3.4 * (0.85 - on_time_rate)
               + 22  * (defect_rate - 0.02)
               + 0.30 * (lead_time_std_days - 1)
               + 2.2 * (price_index - 1)
               + 1.6 * (capacity_utilisation - 0.70)
               + 1.9 * (0.90 - fill_rate)
               + g_i

   So the Bayes-optimal AUC is well below 1.0 and reported metrics are honest.

Inventory snapshots are simulated with an (s, S) policy driven by the *real*
weekly demand series from DataCo, which keeps demand shape realistic while the
stock levels themselves are labelled synthetic.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("synthetic")
SEED = settings.random_seed

COUNTRIES = [
    ("China", "East Asia"), ("India", "South Asia"), ("Vietnam", "Southeast Asia"),
    ("Turkey", "Middle East"), ("Germany", "Europe"), ("Italy", "Europe"),
    ("Egypt", "Middle East"), ("United States", "North America"), ("Brazil", "South America"),
    ("Poland", "Europe"), ("Malaysia", "Southeast Asia"), ("Morocco", "Middle East"),
]
NAME_A = ["Apex", "Meridian", "Northwind", "Vertex", "Atlas", "Orion", "Kestrel", "Blue Harbor",
          "Ironline", "Sunfield", "Delta", "Nova", "Cedar", "Granite", "Falcon", "Silverline",
          "Prime", "Horizon", "Tessera", "Cobalt"]
NAME_B = ["Components", "Logistics", "Manufacturing", "Trading", "Industries", "Supply Co",
          "Materials", "Works", "Global", "Partners"]
CERTS = ["ISO9001", "ISO9001;ISO14001", "ISO9001;IATF16949", "", "ISO9001;ISO45001", "ISO14001"]


def build_suppliers(products: pd.DataFrame, n: int = 60, demand: pd.DataFrame | None = None) -> pd.DataFrame:
    """Suppliers cover the ten largest categories by *demand volume* (~6 suppliers each),
    so every high-volume product has real sourcing alternatives to choose between."""
    rng = np.random.default_rng(SEED)
    if demand is not None:
        vol = (demand.merge(products[["product_card_id", "category"]], on="product_card_id")
               .groupby("category")["units"].sum().nlargest(10))
        cats = vol.index.tolist()
    else:
        cats = products["category"].value_counts().head(10).index.tolist()
    rows = []
    for i in range(n):
        country, region = COUNTRIES[rng.integers(len(COUNTRIES))]
        cat = cats[i % len(cats)]
        reliability = float(rng.beta(6, 2.4))
        rows.append({
            "supplier_id": f"SUP-{i + 1:03d}",
            "name": f"{NAME_A[i % len(NAME_A)]} {NAME_B[(i // len(NAME_A)) % len(NAME_B)]}",
            "country": country,
            "region": region,
            "category": cat,
            "tier": int(1 if reliability > 0.78 else (2 if reliability > 0.6 else 3)),
            "capacity_units_month": int(rng.integers(900, 9000)),
            "unit_cost_index": round(float(np.clip(rng.normal(1.0, 0.12), 0.75, 1.35)), 3),
            "lead_time_days_promised": float(rng.choice([10, 14, 18, 21, 28, 35])),
            "quality_certifications": CERTS[rng.integers(len(CERTS))],
            "years_active": round(float(rng.uniform(1.5, 25)), 1),
            "latent_reliability": round(reliability, 4),
            "latent_fragility": round(float(rng.normal(0, 0.6)), 4),
            "is_synthetic": True,
        })
    return pd.DataFrame(rows)


def build_supplier_panel(suppliers: pd.DataFrame, months: int = 36) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    month_index = pd.period_range("2015-02", periods=months, freq="M")
    rows = []
    for s in suppliers.itertuples(index=False):
        u = s.latent_reliability
        g = s.latent_fragility
        drift = rng.normal(0, 0.004, months).cumsum()          # slow performance drift
        for t, m in enumerate(month_index):
            season = 0.03 * np.sin(2 * np.pi * (m.month - 1) / 12)
            on_time = float(np.clip(u + drift[t] + season + rng.normal(0, 0.05), 0.30, 0.995))
            defect = float(np.clip((1 - u) * 0.055 + rng.normal(0, 0.008) + 0.002, 0.0005, 0.20))
            lead_mean = float(np.clip(s.lead_time_days_promised * (1 + (1 - u) * 0.35) + rng.normal(0, 1.2), 6, 70))
            lead_std = float(np.clip(0.8 + (1 - u) * 4.5 + rng.normal(0, 0.5), 0.2, 14))
            price_index = float(np.clip(1 + (1 - u) * 0.08 + rng.normal(0, 0.045) + 0.004 * t, 0.8, 1.5))
            fill = float(np.clip(on_time - 0.04 + rng.normal(0, 0.035), 0.25, 0.999))
            orders = int(max(4, rng.poisson(max(6, s.capacity_units_month / 900))))
            util = float(np.clip(orders * 145 / s.capacity_units_month * rng.uniform(0.85, 1.15), 0.05, 1.25))

            logit = (-2.35
                     + 3.4 * (0.85 - on_time)
                     + 22 * (defect - 0.02)
                     + 0.30 * (lead_std - 1)
                     + 2.2 * (price_index - 1)
                     + 1.6 * (util - 0.70)
                     + 1.9 * (0.90 - fill)
                     + g)
            p = 1 / (1 + np.exp(-logit))
            label = int(rng.random() < p)
            rows.append({
                "supplier_id": s.supplier_id,
                "month": m.to_timestamp().date(),
                "orders_received": orders,
                "on_time_rate": round(on_time, 4),
                "defect_rate": round(defect, 4),
                "avg_lead_time_days": round(lead_mean, 2),
                "lead_time_std_days": round(lead_std, 2),
                "price_index": round(price_index, 4),
                "fill_rate": round(fill, 4),
                "capacity_utilisation": round(util, 4),
                "disruption_events": int(rng.poisson(max(0.05, p * 2.2))),
                "disruption_next_month": label,
                "is_synthetic": True,
            })
    return pd.DataFrame(rows)


DEMAND_END = pd.Timestamp("2017-09-25")  # DataCo demand collapses after 2017-09 (see DATA_AUDIT)


def build_inventory(products: pd.DataFrame, demand: pd.DataFrame, top_n: int = 60, weeks: int = 52,
                    end: pd.Timestamp | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 2)
    totals = demand.groupby("product_card_id")["units"].sum().sort_values(ascending=False)
    keep = totals.head(top_n).index
    price = products.set_index("product_card_id")["unit_price"]
    cat = products.set_index("product_card_id")["category"]

    demand = demand.copy()
    demand["demand_date"] = pd.to_datetime(demand["demand_date"])
    end = pd.Timestamp(end) if end is not None else DEMAND_END
    demand = demand[demand["demand_date"] <= end]
    start = end - pd.Timedelta(weeks=weeks - 1)
    rows = []
    lead_by_cat = {c: int(rng.choice([7, 14, 21, 28])) for c in products["category"].unique()}
    for pid in keep:
        series = (demand[demand["product_card_id"] == pid]
                  .set_index("demand_date")["units"]
                  .resample("W-MON").sum()
                  .reindex(pd.date_range(start, periods=weeks, freq="W-MON"), fill_value=0))
        lt = lead_by_cat.get(cat.get(pid, ""), 14)
        mu, sd = float(series.mean()), float(series.std(ddof=0)) or 1.0
        # planners differ per product: some run lean, some hold generous cover
        lean = rng.random() < 0.25          # a quarter of SKUs are run on lean cover
        z = float(rng.choice([0.5, 0.9])) if lean else float(rng.choice([1.28, 1.65, 2.33]))
        cover_weeks = int(rng.choice([1, 2])) if lean else int(rng.choice([3, 4]))
        safety = int(np.ceil(z * sd * np.sqrt(max(lt, 7) / 7)))
        rop = int(np.ceil(mu * lt / 7 + safety))
        order_qty = int(np.ceil(max(mu * cover_weeks, 10)))
        on_hand = int(np.ceil(rop * rng.uniform(0.55, 2.0)))
        pipeline: list[tuple[int, int]] = []   # (arrival_week_index, qty)
        for w, (d, units) in enumerate(series.items()):
            arriving = sum(q for a, q in pipeline if a == w)
            on_hand += arriving
            pipeline = [(a, q) for a, q in pipeline if a > w]
            on_hand = max(0, on_hand - int(units))
            in_transit = sum(q for _, q in pipeline)
            if on_hand <= rop:
                pipeline.append((w + max(1, lt // 7), order_qty))
                in_transit += order_qty
            rows.append({
                "product_card_id": int(pid),
                "snapshot_date": d.date(),
                "on_hand": int(on_hand),
                "in_transit": int(in_transit),
                "reorder_point": rop,
                "safety_stock": safety,
                "lead_time_days": lt,
                "unit_cost": round(float(price.get(pid, 100.0)) * 0.62, 2),
                "is_synthetic": True,
            })
    return pd.DataFrame(rows)


def main() -> dict:
    settings.ensure_dirs()
    products = pd.read_parquet(settings.data_processed / "products.parquet")
    demand = pd.read_parquet(settings.data_processed / "demand_daily.parquet")

    suppliers = build_suppliers(products, demand=demand)
    panel = build_supplier_panel(suppliers)
    inventory = build_inventory(products, demand)

    suppliers.drop(columns=["latent_reliability", "latent_fragility"]).to_csv(settings.data_synthetic / "suppliers.csv", index=False)
    panel.to_csv(settings.data_synthetic / "supplier_monthly.csv", index=False)
    inventory.to_csv(settings.data_synthetic / "inventory_snapshots.csv", index=False)

    meta = {
        "seed": SEED,
        "suppliers": len(suppliers),
        "supplier_months": len(panel),
        "inventory_snapshots": len(inventory),
        "disruption_rate": round(float(panel["disruption_next_month"].mean()), 4),
        "disruption_rate_by_tier": {str(k): round(float(v), 4) for k, v in panel.merge(suppliers[["supplier_id", "tier"]], on="supplier_id").groupby("tier")["disruption_next_month"].mean().items()},
        "months": [str(panel["month"].min()), str(panel["month"].max())],
        "inventory_window": [str(inventory["snapshot_date"].min()), str(inventory["snapshot_date"].max())],
        "label_definition": "disruption_next_month: a supplier disruption (line stop, missed delivery window, quality hold or force-majeure event) occurring in month t+1",
    }
    (settings.data_synthetic / "synthetic_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("synthetic written: %s suppliers, %s panel rows, %s inventory rows", len(suppliers), len(panel), len(inventory))
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    main()
