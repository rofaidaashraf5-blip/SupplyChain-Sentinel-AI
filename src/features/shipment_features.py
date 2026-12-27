"""Feature engineering for shipment delay prediction (Module 2, real data).

Leakage control: every feature is available at order time. `days_real`,
`shipping_date`, `delay_days`, `delivery_status` and `is_late` are never used
as inputs. Route priors (market/category/mode late rates) are computed on the
*training period only* and stored with the artifact, so test rows and live
inference see the same, legitimate historical priors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = [
    "days_scheduled", "quantity", "unit_price", "discount_rate", "item_count",
    "order_month", "order_dow", "order_quarter", "log_unit_price",
    "prior_market_late", "prior_category_late", "prior_mode_late",
]
CATEGORICAL = ["shipping_mode", "category", "department", "market", "region", "customer_segment"]
TARGET = "is_late"
EXCLUDED_STATUSES = ("CANCELED", "SUSPECTED_FRAUD")


def build_priors(df: pd.DataFrame, target: str = TARGET) -> dict:
    """Historical late rates from a training slice (used for both train and inference)."""
    global_rate = float(df[target].mean())
    priors = {"global": round(global_rate, 4)}
    for col, key in (("market", "market"), ("category", "category"), ("shipping_mode", "mode")):
        priors[key] = {str(k): round(float(v), 4) for k, v in df.groupby(col)[target].mean().items()}
    return priors


def make_features(df: pd.DataFrame, priors: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["days_scheduled"] = df["days_scheduled"].astype(float)
    out["quantity"] = df["quantity"].astype(float)
    out["unit_price"] = df["unit_price"].astype(float)
    out["discount_rate"] = df["discount_rate"].astype(float)
    out["item_count"] = df.get("item_count", pd.Series(1, index=df.index)).astype(float)
    od = pd.to_datetime(df["order_date"])
    out["order_month"] = od.dt.month.astype(float)
    out["order_dow"] = od.dt.dayofweek.astype(float)
    out["order_quarter"] = od.dt.quarter.astype(float)
    out["log_unit_price"] = np.log1p(out["unit_price"].clip(lower=0))
    g = priors.get("global", 0.5)
    out["prior_market_late"] = df["market"].astype(str).map(priors.get("market", {})).fillna(g)
    out["prior_category_late"] = df["category"].astype(str).map(priors.get("category", {})).fillna(g)
    out["prior_mode_late"] = df["shipping_mode"].astype(str).map(priors.get("mode", {})).fillna(g)
    for col in CATEGORICAL:
        out[col] = df[col].astype(str) if col in df.columns else "unknown"
    return out[NUMERIC + CATEGORICAL]


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["order_status"].isin(EXCLUDED_STATUSES)].copy() if "order_status" in df.columns else df.copy()
    df = df.dropna(subset=["order_date", "days_scheduled", "days_real", TARGET])
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df.sort_values("order_date").reset_index(drop=True)
