"""Page 6 - Decision and Optimization Center."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, AMBER, GREEN, RED, kpi_row, note, section, style
from src.optimization.recommender import recommend


@st.cache_data(ttl=300)
def _products():
    return loader.read_sql("""
        SELECT p.product_card_id, p.name, p.category, SUM(d.units) AS units
        FROM products p JOIN demand_history d ON d.product_card_id = p.product_card_id
        GROUP BY 1, 2, 3 ORDER BY units DESC LIMIT 60
    """)


@st.cache_data(ttl=300)
def _recommend(product_id: int, demand: int | None):
    return recommend(product_id, demand)


def render() -> None:
    st.title("Decision & Optimization Center")
    st.caption("Alternative supplier comparison and capacity-constrained allocation across four scenarios.")

    prods = _products()
    c1, c2 = st.columns([3, 2])
    with c1:
        pid = st.selectbox("Product", prods["product_card_id"].tolist(),
                           format_func=lambda p: f"{p} - {prods.loc[prods.product_card_id == p, 'name'].iloc[0]}")
    with c2:
        demand = st.number_input("Order quantity (units)", min_value=50, max_value=50000, value=2000, step=50)

    res = _recommend(int(pid), int(demand))
    if "error" in res:
        st.error(res["error"])
        return

    if res.get("constraints_relaxed"):
        st.warning(res.get("constraints_relaxed_reason"))

    kpi_row([
        ("Candidates considered", str(res["candidates_considered"]), "same category"),
        ("Eligible after constraints", str(res["candidates_eligible"]), "quality and risk floors"),
        ("Demand", f"{res['demand']:,}", "units this period"),
        ("Scenario status", res["scenarios"][0]["status"], res["scenarios"][0]["solver"].split("[")[0]),
    ])

    section("Scenario comparison")
    table = pd.DataFrame([{k: s[k] for k in ("scenario", "status", "suppliers_used", "total_cost_index",
                                             "expected_risk", "expected_lead_time", "hhi", "capacity_gap")}
                          for s in res["scenarios"]])
    st.dataframe(table.round(4), width="stretch", hide_index=True)

    left, right = st.columns([3, 2])
    with left:
        section("Allocation - balanced scenario")
        bal = next((s for s in res["scenarios"] if s["scenario"] == "balanced"), res["scenarios"][0])
        allocs = pd.DataFrame(bal.get("allocations", []))
        if not allocs.empty:
            fig = px.bar(allocs, x="name", y="units", color="risk", color_continuous_scale=["#1e3a5f", AMBER, RED],
                         hover_data=["share", "lead_time_days", "defect_rate"])
            st.plotly_chart(style(fig), width="stretch")
        else:
            st.info("No allocation produced for this scenario.")
    with right:
        section("Trade-off: cost vs risk")
        fig = px.scatter(table, x="total_cost_index", y="expected_risk", color="scenario",
                         symbol="scenario", size="suppliers_used", hover_data=["expected_lead_time", "hhi"],
                         color_discrete_sequence=[AMBER, ACCENT, GREEN, RED],
                         labels={"total_cost_index": "cost index", "expected_risk": "expected risk",
                                 "expected_lead_time": "lead time (days)"})
        fig.update_traces(marker=dict(size=16, line=dict(width=1, color="#0b1622")))
        fig.update_layout(title="Cost vs risk by scenario", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(style(fig), width="stretch")

    section("Supplier candidates")
    st.dataframe(pd.DataFrame(res["candidate_table"]), width="stretch", hide_index=True)
    st.caption("Constraints: " + ", ".join(f"{k} = {v}" for k, v in res["constraints"].items()))
    note("Allocation is solved as a mixed-integer program (OR-Tools / SCIP): capacity caps, a minimum lot "
         "for any supplier used, and a 65% concentration cap. Suppliers that fail the quality or risk floor "
         "are never recommended; if none pass, the page says so instead of quietly relaxing the rule.")
