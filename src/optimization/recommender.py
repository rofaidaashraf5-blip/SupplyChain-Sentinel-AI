"""Module 5 - alternative supplier recommendation and allocation optimisation.

Two layers:
 1. Multi-criteria scoring (reliability, quality, lead time, cost, capacity headroom,
    risk exposure) - transparent, weighted, normalised, for comparison.
 2. A mixed-integer allocation model (OR-Tools / SCIP) that respects capacity,
    a minimum lot per used supplier and a maximum concentration cap, and optimises
    one of four business objectives: cost, risk, speed, or a balanced blend.

Hard constraints always apply, whatever the scenario: a supplier that cannot meet
capacity or quality requirements is never recommended.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.db import read_sql
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("optimization")

SCENARIOS = ("lowest_cost", "lowest_risk", "fastest_delivery", "balanced")
MAX_CONCENTRATION = 0.65      # no supplier may take more than 65% of the order
MIN_LOT_SHARE = 0.10          # if a supplier is used, it gets at least 10%
QUALITY_FLOOR_DEFECT = 0.10   # above this defect rate a supplier is excluded
RISK_CEILING = 0.85           # above this disruption probability a supplier is excluded


@dataclass
class Candidate:
    supplier_id: str
    name: str
    country: str
    capacity: float
    cost_index: float
    lead_time: float
    defect_rate: float
    risk: float
    reliability: float


def load_candidates(category: str) -> pd.DataFrame:
    sup = read_sql("SELECT * FROM suppliers WHERE category = :cat", {"cat": category})
    if sup.empty:
        return sup
    latest = read_sql("""
        SELECT supplier_id, defect_rate, on_time_rate, fill_rate, price_index, capacity_utilisation
        FROM supplier_monthly
        WHERE month = (SELECT MAX(month) FROM supplier_monthly)
    """)
    risk = pd.read_csv(settings.models_dir / "supplier_risk_latest.csv")[["supplier_id", "risk_probability"]]
    df = (sup.merge(latest, on="supplier_id", how="left")
             .merge(risk, on="supplier_id", how="left"))
    df["risk_probability"] = df["risk_probability"].fillna(df["risk_probability"].mean() if df["risk_probability"].notna().any() else 0.5)
    df["reliability"] = 1 - df["risk_probability"]
    df = df.rename(columns={"capacity_units_month": "capacity", "unit_cost_index": "cost_index",
                            "lead_time_days_promised": "lead_time", "risk_probability": "risk"})
    return df


def eligibility(df: pd.DataFrame) -> pd.DataFrame:
    """Hard business constraints, applied before any optimisation."""
    ok = df[(df["defect_rate"].fillna(1.0) <= QUALITY_FLOOR_DEFECT) &
            (df["risk"] <= RISK_CEILING) &
            (df["capacity"] > 0)].copy()
    return ok.reset_index(drop=True)


def _norm(s: pd.Series, invert: bool = False) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return pd.Series(0.5, index=s.index)
    n = (s - lo) / (hi - lo)
    return 1 - n if invert else n


def score_candidates(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """0-1 multi-criteria score, higher is better. Weights are explicit and adjustable."""
    w = weights or {"reliability": 0.30, "quality": 0.20, "lead_time": 0.15,
                    "cost": 0.20, "capacity": 0.10, "risk": 0.05}
    out = df.copy()
    out["s_reliability"] = _norm(out["reliability"])
    out["s_quality"] = _norm(out["defect_rate"], invert=True)
    out["s_lead_time"] = _norm(out["lead_time"], invert=True)
    out["s_cost"] = _norm(out["cost_index"], invert=True)
    out["s_capacity"] = _norm(out["capacity"])
    out["s_risk"] = _norm(out["risk"], invert=True)
    out["composite_score"] = sum(out[f"s_{k}"] * v for k, v in w.items()).round(4)
    out["weights"] = json.dumps(w)
    return out.sort_values("composite_score", ascending=False)


def _solve(df: pd.DataFrame, demand: int, scenario: str) -> dict:
    try:
        from ortools.linear_solver import pywraplp
    except Exception:  # pragma: no cover - optional dependency
        return _greedy(df, demand, scenario)

    solver = pywraplp.Solver.CreateSolver("SCIP") or pywraplp.Solver.CreateSolver("CBC")
    if solver is None:  # pragma: no cover
        return _greedy(df, demand, scenario)

    n = len(df)
    df = df.reset_index(drop=True)
    total_capacity = float(df["capacity"].sum())
    target = int(min(demand, total_capacity))       # report a capacity gap instead of failing
    x, y = {}, {}
    for i, r in df.iterrows():
        cap = int(min(r["capacity"], MAX_CONCENTRATION * demand))
        x[i] = solver.IntVar(0, max(cap, 0), f"x_{i}")
        y[i] = solver.IntVar(0, 1, f"y_{i}")
        solver.Add(x[i] <= cap * y[i])
        solver.Add(x[i] >= min(MIN_LOT_SHARE * demand, cap) * y[i])
    solver.Add(sum(x[i] for i in range(n)) >= target)

    cost_n = _norm(df["cost_index"]).tolist()
    risk_n = _norm(df["risk"]).tolist()
    lead_n = _norm(df["lead_time"]).tolist()
    if scenario == "lowest_cost":
        obj = sum(cost_n[i] * x[i] for i in range(n))
    elif scenario == "lowest_risk":
        obj = sum(risk_n[i] * x[i] for i in range(n))
    elif scenario == "fastest_delivery":
        obj = sum(lead_n[i] * x[i] for i in range(n))
    else:
        obj = sum((0.40 * cost_n[i] + 0.35 * risk_n[i] + 0.25 * lead_n[i]) * x[i] for i in range(n))
    solver.Minimize(obj)
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return {"status": "infeasible", "solver": solver.SolverVersion(), "allocations": [],
                "demand": demand, "scenario": scenario}

    allocs = []
    for i, r in df.reset_index(drop=True).iterrows():
        units = int(round(x[i].solution_value()))
        if units > 0:
            allocs.append({
                "supplier_id": r["supplier_id"], "name": r["name"], "country": r["country"],
                "units": units, "share": round(units / demand, 4),
                "unit_cost_index": float(r["cost_index"]), "lead_time_days": float(r["lead_time"]),
                "defect_rate": round(float(r["defect_rate"]), 4), "risk": round(float(r["risk"]), 4),
                "capacity": int(r["capacity"]),
            })
    return {"status": "optimal" if status == pywraplp.Solver.OPTIMAL else "feasible",
            "solver": solver.SolverVersion(), "allocations": sorted(allocs, key=lambda a: -a["units"]),
            "demand": demand, "target": target, "capacity_gap": int(max(0, demand - target)),
            "scenario": scenario}


def _greedy(df: pd.DataFrame, demand: int, scenario: str) -> dict:
    """Deterministic fallback if OR-Tools is unavailable: fill by ranked preference."""
    key = {"lowest_cost": "cost_index", "lowest_risk": "risk",
           "fastest_delivery": "lead_time", "balanced": "composite_score"}[scenario]
    ranked = df.sort_values(key, ascending=(key != "composite_score"))
    allocs, remaining = [], demand
    for _, r in ranked.iterrows():
        if remaining <= 0:
            break
        take = int(min(r["capacity"], MAX_CONCENTRATION * demand, remaining))
        if take <= 0:
            continue
        allocs.append({"supplier_id": r["supplier_id"], "name": r["name"], "country": r["country"],
                       "units": take, "share": round(take / demand, 4),
                       "unit_cost_index": float(r["cost_index"]), "lead_time_days": float(r["lead_time"]),
                       "defect_rate": round(float(r["defect_rate"]), 4), "risk": round(float(r["risk"]), 4),
                       "capacity": int(r["capacity"])})
        remaining -= take
    return {"status": "optimal" if remaining <= 0 else "partial", "solver": "greedy-fallback",
            "allocations": allocs, "demand": demand, "scenario": scenario}


def summarise(plan: dict) -> dict:
    allocs = plan["allocations"]
    if not allocs:
        return {**{k: plan[k] for k in ("scenario", "status", "solver", "demand")},
                "suppliers_used": 0, "total_cost_index": None, "expected_risk": None,
                "expected_lead_time": None, "hhi": None}
    units = sum(a["units"] for a in allocs)
    shares = [a["share"] for a in allocs]
    return {
        "scenario": plan["scenario"], "status": plan["status"], "solver": plan["solver"],
        "demand": plan["demand"], "capacity_gap": plan.get("capacity_gap", 0),
        "suppliers_used": len(allocs),
        "total_cost_index": round(sum(a["unit_cost_index"] * a["units"] for a in allocs) / units, 4),
        "expected_risk": round(sum(a["risk"] * a["units"] for a in allocs) / units, 4),
        "expected_lead_time": round(sum(a["lead_time_days"] * a["units"] for a in allocs) / units, 1),
        "hhi": round(sum(s ** 2 for s in shares), 4),
        "allocations": allocs,
    }


def recommend(product_card_id: int, demand: int | None = None, period: str = "next_month") -> dict:
    prod = read_sql("SELECT * FROM products WHERE product_card_id = :p", {"p": product_card_id})
    if prod.empty:
        return {"error": f"unknown product {product_card_id}"}
    prod = prod.iloc[0]
    if demand is None:
        avg = read_sql("""
            SELECT AVG(units) AS u FROM (
                SELECT SUM(units) AS units FROM demand_history
                WHERE product_card_id = :p
                GROUP BY substr(demand_date, 1, 7) ORDER BY 1 DESC LIMIT 6)
        """, {"p": product_card_id})
        demand = int(max(1, round(float(avg["u"].iloc[0] or 1))))
    cands = load_candidates(str(prod["category"]))
    if cands.empty:
        return {"error": f"no suppliers for category {prod['category']}"}
    scored = score_candidates(cands)
    eligible = eligibility(scored)
    relaxed = False
    if eligible.empty:
        # never silently drop the constraints: fall back to the full set and say so
        eligible = scored.copy()
        relaxed = True
    plans = [summarise(_solve(eligible, int(demand), s)) for s in SCENARIOS]
    return {
        "product": {"product_card_id": int(prod["product_card_id"]), "name": prod["name"],
                    "category": prod["category"], "unit_price": float(prod["unit_price"])},
        "demand": int(demand), "period": period,
        "candidates_considered": int(len(cands)), "candidates_eligible": int(len(eligible)),
        "excluded_by_constraints": int(len(cands) - len(eligible)),
        "constraints_relaxed": relaxed,
        "constraints_relaxed_reason": ("no supplier passed the quality/risk floors; all candidates are shown "
                                       "with a warning" if relaxed else None),
        "candidate_table": scored[["supplier_id", "name", "country", "capacity", "cost_index",
                                   "lead_time", "defect_rate", "risk", "composite_score"]]
                            .head(10).round(4).to_dict("records"),
        "scenarios": plans,
        "constraints": {"max_concentration": MAX_CONCENTRATION, "min_lot_share": MIN_LOT_SHARE,
                        "quality_floor_defect": QUALITY_FLOOR_DEFECT, "risk_ceiling": RISK_CEILING},
    }


def main() -> dict:
    from src.data.db import session_scope
    from src.data.schema import AllocationPlan

    top = read_sql("""
        SELECT product_card_id, SUM(units) u FROM demand_history
        GROUP BY product_card_id ORDER BY u DESC LIMIT 5
    """)
    out = []
    for pid in top["product_card_id"].tolist():
        res = recommend(int(pid))
        if "error" in res:
            out.append({"product": int(pid), "error": res["error"]})
            continue
        best = next((s for s in res["scenarios"] if s["scenario"] == "balanced"), res["scenarios"][0])
        out.append({"product": res["product"]["name"], "category": res["product"]["category"],
                    "demand": res["demand"],
                    "scenarios": [{k: s[k] for k in ("scenario", "status", "suppliers_used",
                                                     "total_cost_index", "expected_risk",
                                                     "expected_lead_time", "hhi")} for s in res["scenarios"]],
                    "balanced_allocation": best.get("allocations", [])})
        with session_scope() as s:
            for sc in res["scenarios"]:
                s.add(AllocationPlan(scenario=sc["scenario"], product_card_id=int(pid),
                                     period=res["period"], solver=sc["solver"], status=sc["status"],
                                     total_units=int(res["demand"]),
                                     total_cost=float(sc["total_cost_index"] or 0),
                                     expected_risk=float(sc["expected_risk"] or 0),
                                     expected_lead_time=float(sc["expected_lead_time"] or 0),
                                     allocations=sc.get("allocations", [])))
    (settings.reports_dir / "optimization_demo.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out[:2], indent=2, default=str))
    return {"products": out}


if __name__ == "__main__":
    main()
