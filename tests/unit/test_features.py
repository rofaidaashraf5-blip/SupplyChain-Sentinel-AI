"""Feature engineering: shapes, no leakage, priors applied."""
from __future__ import annotations

import pandas as pd

from src.features.shipment_features import CATEGORICAL, NUMERIC, build_priors, make_features, prepare_training_frame
from src.features.supplier_features import build_panel, make_features as supplier_features


def test_shipment_feature_matrix_shape(shipment_frame, priors):
    X = make_features(shipment_frame, priors)
    assert list(X.columns) == NUMERIC + CATEGORICAL
    assert len(X) == len(shipment_frame)
    assert X[NUMERIC].notna().all().all()


def test_no_target_leakage_in_features(shipment_frame, priors):
    X = make_features(shipment_frame, priors)
    for leaked in ("is_late", "days_real", "delay_days", "delivery_status", "shipping_date"):
        assert leaked not in X.columns


def test_priors_are_applied_from_training_period(shipment_frame):
    train = shipment_frame[shipment_frame["order_date"] < "2017-10-01"]
    priors = build_priors(train)
    X = make_features(shipment_frame, priors)
    expected = shipment_frame["shipping_mode"].map(priors["mode"])
    assert (X["prior_mode_late"] - expected).abs().max() < 1e-9


def test_unknown_category_falls_back_to_global_prior(shipment_frame, priors):
    df = shipment_frame.copy()
    df.loc[0, "shipping_mode"] = "Hyperloop"
    X = make_features(df, priors)
    assert X.loc[0, "prior_mode_late"] == priors["global"]


def test_cancelled_orders_are_excluded_from_training(shipment_frame):
    prepared = prepare_training_frame(shipment_frame)
    assert "CANCELED" not in set(prepared["order_status"])
    assert "SUSPECTED_FRAUD" not in set(prepared["order_status"])


def test_supplier_panel_adds_rolling_and_delta_features():
    import numpy as np

    months = pd.date_range("2016-01-31", periods=8, freq="ME")
    panel = pd.DataFrame({
        "supplier_id": ["SUP-001"] * 8,
        "month": months,
        "orders_received": 10,
        "on_time_rate": np.linspace(0.9, 0.6, 8),
        "defect_rate": np.linspace(0.01, 0.05, 8),
        "avg_lead_time_days": 20.0,
        "lead_time_std_days": 2.0,
        "price_index": 1.0,
        "fill_rate": 0.9,
        "capacity_utilisation": 0.7,
        "disruption_events": 0,
        "disruption_next_month": [0, 0, 0, 1, 0, 0, 1, 0],
    })
    suppliers = pd.DataFrame({
        "supplier_id": ["SUP-001"], "name": ["A"], "country": ["India"], "region": ["South Asia"],
        "category": ["Cleats"], "tier": [2], "capacity_units_month": [2000],
        "unit_cost_index": [1.0], "lead_time_days_promised": [21.0],
        "quality_certifications": ["ISO9001"], "years_active": [5.0],
    })
    built = build_panel(panel, suppliers)
    assert len(built) == 7                     # first month dropped (no delta)
    assert "on_time_rate_roll3" in built.columns
    assert built["on_time_rate_delta"].notna().all()
    X = supplier_features(built)
    assert X.shape[0] == len(built)
