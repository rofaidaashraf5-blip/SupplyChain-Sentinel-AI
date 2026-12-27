"""Risk engine: combination, renormalisation, categories, alerts."""
from __future__ import annotations

import pandas as pd

from src.risk.scoring import build_alerts, categorise, combine


def test_combine_returns_weighted_average():
    score, comps = combine(1.0, 0.0, 0.0)
    w = comps["supplier"]["weight"]
    assert abs(score - w) < 1e-6
    assert comps["combined_type"].startswith("weighted_heuristic_index")


def test_missing_component_is_renormalised_not_zeroed():
    full, _ = combine(0.8, 0.8, 0.8)
    partial, comps = combine(0.8, None, None)
    assert abs(full - partial) < 1e-6            # same evidence, no dilution
    assert comps["shipment"]["value"] is None
    assert comps["weights_renormalised_over_available"] == ["supplier"]


def test_categories_follow_configured_thresholds():
    assert categorise(0.05) == "low"
    assert categorise(0.25) == "medium"
    assert categorise(0.40) == "high"
    assert categorise(0.90) == "critical"


def test_score_is_monotonic_in_each_component():
    base, _ = combine(0.3, 0.3, 0.3)
    higher, _ = combine(0.5, 0.3, 0.3)
    assert higher > base


def test_alerts_only_for_high_and_critical():
    suppliers = pd.DataFrame([
        {"entity_type": "supplier", "entity_id": "SUP-1", "combined_score": 0.9, "risk_category": "critical",
         "supplier_component": 0.9, "components": {}},
        {"entity_type": "supplier", "entity_id": "SUP-2", "combined_score": 0.1, "risk_category": "low",
         "supplier_component": 0.1, "components": {}},
    ])
    products = pd.DataFrame([{"entity_type": "product", "entity_id": "1", "combined_score": 0.4,
                              "risk_category": "high", "inventory_component": 0.4, "components": {}}])
    alerts = build_alerts(suppliers, products, pd.DataFrame())
    ids = {a["entity_id"] for a in alerts}
    assert ids == {"SUP-1", "1"}
