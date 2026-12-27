"""Supplier optimisation: hard constraints and scenario behaviour."""
from __future__ import annotations

from src.optimization.recommender import (
    MAX_CONCENTRATION, MIN_LOT_SHARE, _solve, eligibility, score_candidates, summarise,
)


def test_eligibility_drops_high_defect_and_high_risk(supplier_candidates):
    eligible = eligibility(supplier_candidates)
    assert (eligible["defect_rate"] <= 0.10).all()
    assert (eligible["risk"] <= 0.85).all()


def test_scores_are_bounded(supplier_candidates):
    scored = score_candidates(supplier_candidates)
    assert scored["composite_score"].between(0, 1).all()
    assert scored["composite_score"].is_monotonic_decreasing


def test_allocation_respects_capacity_and_concentration(supplier_candidates):
    eligible = eligibility(score_candidates(supplier_candidates))
    demand = 4000
    plan = _solve(eligible, demand, "balanced")
    assert plan["status"] in ("optimal", "feasible")
    allocs = plan["allocations"]
    assert allocs, "expected a non-empty allocation"
    caps = dict(zip(eligible["supplier_id"], eligible["capacity"]))
    for a in allocs:
        assert a["units"] <= caps[a["supplier_id"]]
        assert a["share"] <= MAX_CONCENTRATION + 1e-9
        assert a["share"] >= MIN_LOT_SHARE - 1e-9


def test_scenarios_produce_different_tradeoffs(supplier_candidates):
    eligible = eligibility(score_candidates(supplier_candidates))
    cheap = summarise(_solve(eligible, 4000, "lowest_cost"))
    safe = summarise(_solve(eligible, 4000, "lowest_risk"))
    assert cheap["total_cost_index"] <= safe["total_cost_index"] + 1e-9
    assert safe["expected_risk"] <= cheap["expected_risk"] + 1e-9


def test_capacity_gap_is_reported_not_silently_ignored(supplier_candidates):
    eligible = eligibility(score_candidates(supplier_candidates))
    plan = _solve(eligible, 50000, "balanced")
    summary = summarise(plan)
    assert summary["capacity_gap"] > 0
    assert summary["status"] in ("optimal", "feasible")


def test_hhi_is_one_for_a_single_supplier():
    plan = {"scenario": "balanced", "status": "optimal", "solver": "test", "demand": 100,
            "allocations": [{"supplier_id": "SUP-1", "units": 100, "share": 1.0, "unit_cost_index": 1.0,
                             "lead_time_days": 10, "defect_rate": 0.01, "risk": 0.1, "capacity": 500}]}
    assert summarise(plan)["hhi"] == 1.0
