"""Saved artifacts load and produce sane predictions."""
from __future__ import annotations

import pandas as pd
import pytest

from src.models.common import load_artifact


def test_shipment_delay_bundle_predicts_probabilities(shipment_frame, priors):
    from src.features.shipment_features import make_features

    bundle = load_artifact("shipment_delay")
    X = make_features(shipment_frame, bundle["priors"])
    p = bundle["model"].predict_proba(X)[:, 1]
    assert len(p) == len(X)
    assert ((p >= 0) & (p <= 1)).all()
    assert 0 < bundle["operating_threshold"] < 1


def test_shipment_delay_is_monotonic_in_shipping_mode(shipment_frame):
    """First Class must score higher than Standard Class for identical features."""
    from src.features.shipment_features import make_features

    bundle = load_artifact("shipment_delay")
    base = shipment_frame.iloc[[0]].copy()
    first = base.assign(shipping_mode="First Class")
    standard = base.assign(shipping_mode="Standard Class")
    p_first = bundle["model"].predict_proba(make_features(first, bundle["priors"]))[0, 1]
    p_standard = bundle["model"].predict_proba(make_features(standard, bundle["priors"]))[0, 1]
    assert p_first > p_standard


def test_regressor_predicts_plausible_delivery_days(shipment_frame):
    from src.features.shipment_features import make_features

    reg = load_artifact("shipment_delay_regressor")
    X = make_features(shipment_frame, load_artifact("shipment_delay")["priors"])[reg["features"]]
    pred = reg["model"].predict(X)
    assert len(pred) == len(X)
    assert (pred > -5).all() and (pred < 30).all()


def test_supplier_risk_bundle_predicts(supplier_candidates):
    from src.features.supplier_features import CATEGORICAL, NUMERIC, make_features

    bundle = load_artifact("supplier_risk")
    frame = pd.DataFrame([{
        **{c: 0.5 for c in NUMERIC},
        "orders_received": 12, "tier": 2.0, "capacity_units_month": 2000.0,
        "unit_cost_index": 1.0, "lead_time_days_promised": 21.0, "years_active": 6.0,
        "has_certification": 1, "month_num": 6, "supplier_age_months": 12,
        "category": "Cleats", "region": "South Asia", "country": "India",
    }])
    p = bundle["model"].predict_proba(make_features(frame)[NUMERIC + CATEGORICAL])[:, 1]
    assert 0 <= p[0] <= 1


def test_rag_index_loads_and_searches():
    from src.rag.retriever import RAGIndex

    idx = RAGIndex.load()
    hits = idx.search("supplier risk", k=3)
    assert hits and all("ref" in h for h in hits)
