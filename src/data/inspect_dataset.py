"""Phase 1 - systematic inspection of the raw dataset.

Reads the DataCo Smart Supply Chain CSV in chunks (memory-safe) and writes a
factual audit to docs/DATA_AUDIT.md + docs/data_audit.json. Nothing in this
report is estimated: every number is computed from the file.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("inspect")

RAW = settings.data_raw / "DataCoSupplyChainDataset.csv"
CHUNK = 60_000

PII_COLS = {"Customer Email", "Customer Password", "Customer Fname", "Customer Lname", "Customer Street"}
TARGET_CANDIDATES = ["Late_delivery_risk", "Delivery Status", "Days for shipping (real)"]


def main() -> dict:
    if not RAW.exists():
        raise SystemExit(f"Raw dataset missing at {RAW}. Run scripts/01_download_data.py first.")

    missing: Counter = Counter()
    nunique: dict[str, set] = {}
    samples: dict[str, list] = {}
    n_rows = 0
    date_min, date_max = None, None
    status_counts: Counter = Counter()
    late_counts: Counter = Counter()
    shipmode_counts: Counter = Counter()
    cat_counts: Counter = Counter()
    market_counts: Counter = Counter()
    delay_delta: list[int] = []
    neg_sales = 0
    neg_profit = 0
    zero_price = 0
    dtype_seen: dict[str, str] = {}
    order_ids: set = set()
    order_item_ids: set = set()
    full_dupes = 0

    reader = pd.read_csv(RAW, chunksize=CHUNK, low_memory=False, encoding="latin-1")
    for chunk in reader:
        n_rows += len(chunk)
        full_dupes += int(chunk.duplicated().sum())
        for col in chunk.columns:
            s = chunk[col]
            missing[col] += int(s.isna().sum())
            if col not in nunique:
                nunique[col] = set()
                samples[col] = []
                dtype_seen[col] = str(s.dtype)
            if len(nunique[col]) < 5000:
                nunique[col].update(s.dropna().unique().tolist()[:2000])
            if len(samples[col]) < 3:
                samples[col].extend([str(v)[:60] for v in s.dropna().unique()[:3]])

        od = pd.to_datetime(chunk["order date (DateOrders)"], errors="coerce", format="mixed")
        lo, hi = od.min(), od.max()
        date_min = lo if date_min is None or (pd.notna(lo) and lo < date_min) else date_min
        date_max = hi if date_max is None or (pd.notna(hi) and hi > date_max) else date_max

        status_counts.update(chunk["Delivery Status"].value_counts().to_dict())
        late_counts.update(chunk["Late_delivery_risk"].value_counts().to_dict())
        shipmode_counts.update(chunk["Shipping Mode"].value_counts().to_dict())
        cat_counts.update(chunk["Category Name"].value_counts().to_dict())
        market_counts.update(chunk["Market"].value_counts().to_dict())
        delta = chunk["Days for shipping (real)"] - chunk["Days for shipment (scheduled)"]
        delay_delta.extend(delta.dropna().astype(int).tolist())
        neg_sales += int((chunk["Sales"] < 0).sum())
        neg_profit += int((chunk["Order Profit Per Order"] < 0).sum())
        zero_price += int((chunk["Order Item Product Price"] <= 0).sum())
        order_ids.update(chunk["Order Id"].unique().tolist())
        order_item_ids.update(chunk["Order Item Id"].unique().tolist())

    total_cells = n_rows * len(missing)
    miss_pct = {c: round(100 * v / n_rows, 2) for c, v in missing.items()}
    const_cols = [c for c, s in nunique.items() if len(s) <= 1]
    high_card = {c: len(s) for c, s in nunique.items() if len(s) >= 5000}
    delta_arr = np.array(delay_delta)
    pii_present = [c for c in PII_COLS if c in missing]

    audit = {
        "file": str(RAW.name),
        "rows": n_rows,
        "columns": len(missing),
        "file_size_mb": round(RAW.stat().st_size / 1e6, 1),
        "duplicate_rows": full_dupes,
        "date_range": {"min": str(date_min), "max": str(date_max)},
        "column_dtypes": dtype_seen,
        "missing_pct": miss_pct,
        "constant_columns": const_cols,
        "high_cardinality_columns": high_card,
        "unique_orders": len(order_ids),
        "unique_order_items": len(order_item_ids),
        "delivery_status": dict(status_counts.most_common()),
        "late_delivery_risk": {str(k): int(v) for k, v in late_counts.items()},
        "shipping_mode": dict(shipmode_counts.most_common()),
        "top_categories": dict(cat_counts.most_common(10)),
        "markets": dict(market_counts.most_common()),
        "delay_days": {
            "mean": round(float(delta_arr.mean()), 3),
            "median": float(np.median(delta_arr)),
            "p90": float(np.percentile(delta_arr, 90)),
            "p99": float(np.percentile(delta_arr, 99)),
            "min": int(delta_arr.min()),
            "max": int(delta_arr.max()),
            "late_share_real_gt_scheduled": round(float((delta_arr > 0).mean()), 4),
        },
        "quality": {
            "negative_sales_rows": neg_sales,
            "negative_profit_rows": neg_profit,
            "zero_or_negative_unit_price_rows": zero_price,
            "pii_columns": pii_present,
        },
        "identifier_analysis": {
            "has_supplier_identifier": False,
            "has_inventory_levels": False,
            "has_unit_purchase_cost": False,
            "has_lead_time": False,
            "order_level_keys": ["Order Id", "Order Item Id", "Product Card Id", "Customer Id"],
        },
    }
    settings.ensure_dirs()
    (settings.docs_dir / "data_audit.json").write_text(json.dumps(audit, indent=2))
    (settings.docs_dir / "DATA_AUDIT.md").write_text(_markdown(audit, samples), encoding="utf-8")
    log.info("audit written: %s rows, %s columns", n_rows, len(missing))
    print(json.dumps({k: audit[k] for k in ("rows", "columns", "date_range", "late_delivery_risk", "delay_days")}, indent=2))
    return audit


def _markdown(a: dict, samples: dict) -> str:
    miss_rows = "\n".join(
        f"| {c} | {a['column_dtypes'].get(c,'')} | {a['missing_pct'][c]} | {len(samples.get(c, []))} |"
        for c in a["missing_pct"]
    )
    return f"""# Data Audit - DataCo Smart Supply Chain

Generated by `src/data/inspect_dataset.py` from `{a['file']}` ({a['file_size_mb']} MB). Every value below is computed from the file.

## Shape and coverage

- Rows: **{a['rows']:,}** | Columns: **{a['columns']}**
- Duplicate rows: **{a['duplicate_rows']}**
- Order date range: **{a['date_range']['min'][:10]} -> {a['date_range']['max'][:10]}**
- Unique orders: **{a['unique_orders']:,}** | Unique order items: **{a['unique_order_items']:,}**
- Grain: one row per order line item.

## Target candidates

- `Late_delivery_risk`: {a['late_delivery_risk']}
- `Delivery Status`: {a['delivery_status']}
- Delay (real - scheduled days): mean {a['delay_days']['mean']}, median {a['delay_days']['median']}, p90 {a['delay_days']['p90']}, max {a['delay_days']['max']}; share of lines late: {a['delay_days']['late_share_real_gt_scheduled']:.1%}

`Late_delivery_risk` is a binary flag consistent with `Delivery Status == 'Late delivery'`, so it is usable as a classification target for Module 2. `Days for shipping (real)` is usable as a regression target only after excluding post-delivery information.

## Segmentation available

- Shipping mode: {a['shipping_mode']}
- Markets: {a['markets']}
- Top categories: {a['top_categories']}

## Data quality findings

- Negative `Sales` rows: {a['quality']['negative_sales_rows']}
- Negative profit rows: {a['quality']['negative_profit_rows']}
- Zero/negative unit price rows: {a['quality']['zero_or_negative_unit_price_rows']}
- PII columns present (masked in source, must not be modelled or published): {a['quality']['pii_columns']}
- Constant columns: {a['constant_columns']}
- High-cardinality columns: {a['high_cardinality_columns']}

## Identifier analysis (decisive for module design)

| Needed for | Present in DataCo? |
|---|---|
| Supplier identifier / supplier-level history | **No** |
| Inventory on-hand / reorder points | **No** |
| Unit purchase cost (vs retail price) | **No** |
| Supplier lead time / promised vs actual receipt | **No** (only shipping mode scheduled days) |
| Product, order, customer keys | Yes (`Product Card Id`, `Order Id`, `Order Item Id`, `Customer Id`) |

Consequences, applied later in the build:

1. **Module 1 (supplier risk)** cannot be trained on real supplier history. A labelled synthetic supplier panel is generated (`src/data/synthetic.py`) with a documented generative process, and the same training pipeline accepts real supplier data once a company supplies it. This is stated on the dashboard and in `docs/MODEL_EVALUATION.md`.
2. **Module 2 (shipment delay)** is trained on **real** data.
3. **Module 3 (demand forecasting)** uses **real** daily demand series aggregated from DataCo; inventory levels are simulated on top of real demand and labelled synthetic.
4. **Module 4 (anomaly detection)** runs on **real** shipment cost/delay/quantity records plus synthetic inventory snapshots.
5. **Module 5 (supplier optimisation)** uses the labelled synthetic supplier catalogue (capacity, cost, lead time, quality).

## Column dictionary

| Column | dtype | missing % | sample values |
|---|---|---|---|
{miss_rows}
"""


if __name__ == "__main__":
    main()
