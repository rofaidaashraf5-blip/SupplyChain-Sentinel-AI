"""Feature engineering for supplier risk (Module 1).

Grain: one row per supplier-month. Features come from month t (all observable
at month close); the label is a disruption in month t+1. No feature is derived
from the label period, so there is no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL_COLS = ["on_time_rate", "defect_rate", "avg_lead_time_days", "lead_time_std_days",
             "fill_rate", "price_index", "capacity_utilisation"]

NUMERIC = [
    "orders_received", "on_time_rate", "defect_rate", "avg_lead_time_days", "lead_time_std_days",
    "price_index", "fill_rate", "capacity_utilisation", "disruption_events",
    "on_time_rate_roll3", "defect_rate_roll3", "avg_lead_time_days_roll3", "fill_rate_roll3",
    "price_index_roll3", "on_time_rate_delta", "defect_rate_delta", "lead_time_std_days_delta",
    "month_num", "supplier_age_months", "capacity_units_month", "unit_cost_index",
    "lead_time_days_promised", "years_active", "tier", "has_certification",
]
CATEGORICAL = ["category", "region", "country"]
TARGET = "disruption_next_month"


def build_panel(panel: pd.DataFrame, suppliers: pd.DataFrame) -> pd.DataFrame:
    df = panel.merge(suppliers, on="supplier_id", how="left", suffixes=("", "_sup"))
    df["month"] = pd.to_datetime(df["month"])
    df = df.sort_values(["supplier_id", "month"]).reset_index(drop=True)

    for col in ROLL_COLS:
        df[f"{col}_roll3"] = df.groupby("supplier_id")[col].transform(
            lambda s: s.rolling(3, min_periods=1).mean())
    for col in ["on_time_rate", "defect_rate", "lead_time_std_days"]:
        df[f"{col}_delta"] = df[col] - df.groupby("supplier_id")[col].shift(1)

    df["month_num"] = df["month"].dt.month
    df["supplier_age_months"] = df.groupby("supplier_id").cumcount()
    df["has_certification"] = (df["quality_certifications"].fillna("").astype(str).str.len() > 0).astype(int)
    df["tier"] = df["tier"].astype(float)
    df = df.dropna(subset=["on_time_rate_delta", "defect_rate_delta", "lead_time_std_days_delta"])
    return df.reset_index(drop=True)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in CATEGORICAL:
        out[col] = df[col].astype(str)
    return out


def latest_supplier_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Most recent feature row per supplier (used for live risk scoring)."""
    return (df.sort_values("month").groupby("supplier_id").tail(1)
            .sort_values("supplier_id").reset_index(drop=True))
