"""Page 1 - Executive Overview."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, AMBER, GREEN, RED, kpi_row, note, section, style


@st.cache_data(ttl=120)
def _data():
    kpis = loader.kpis()
    trend = pd.DataFrame(loader.risk_trend(12))
    alerts = loader.read_sql("""
        SELECT alert_type, severity, entity_type, entity_id, message FROM alerts
        ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 ELSE 2 END LIMIT 12
    """)
    modes = loader.read_sql("""
        SELECT shipping_mode, AVG(is_late) AS late_rate, COUNT(*) AS shipments
        FROM shipments GROUP BY 1 ORDER BY late_rate DESC
    """)
    return kpis, trend, alerts, modes


def render() -> None:
    kpis, trend, alerts, modes = _data()
    st.title("Executive Overview")
    st.caption("Live figures computed from the database and the trained models - nothing hardcoded.")

    kpi_row([
        ("Shipments monitored", f"{kpis['shipments']:,}", f"{kpis['orders']:,} orders"),
        ("Late-delivery rate", f"{kpis['late_rate']:.1%}", f"{kpis['late_shipments']:,} late records"),
        ("High / critical suppliers", str(kpis["high_risk_suppliers"]),
         " / ".join(f"{k} {v}" for k, v in kpis["supplier_risk_mix"].items())),
        ("Open alerts", str(sum(kpis["alerts"].values())),
         ", ".join(f"{k} {v}" for k, v in kpis["alerts"].items()) or "none"),
    ])

    left, right = st.columns([3, 2])
    with left:
        section("Supplier performance trend (12 months)")
        if not trend.empty:
            fig = px.line(trend, x="month", y=["on_time_rate", "defect_rate", "disruption_rate"],
                          markers=True, color_discrete_sequence=[ACCENT, RED, AMBER],
                          labels={"value": "rate", "month": "", "variable": "metric"})
            st.plotly_chart(style(fig), width="stretch")
    with right:
        section("Late rate by shipping mode")
        fig = px.bar(modes, x="late_rate", y="shipping_mode", orientation="h",
                     color="late_rate", color_continuous_scale=["#1e3a5f", AMBER, RED])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style(fig), width="stretch")

    section("Latest alerts")
    if alerts.empty:
        st.info("No alerts. Run `python -m src.risk.build_risk_scores` to refresh the risk layer.")
    else:
        st.dataframe(alerts, width="stretch", hide_index=True, height=280)

    section("Risk mix")
    mix = pd.DataFrame([{"category": k, "count": v} for k, v in kpis["supplier_risk_mix"].items()])
    if not mix.empty:
        fig = px.pie(mix, names="category", values="count", hole=0.55,
                     color="category",
                     color_discrete_map={"low": GREEN, "medium": ACCENT, "high": AMBER, "critical": RED})
        st.plotly_chart(style(fig), width="stretch")
    note("The combined risk index is a weighted heuristic over three model outputs, not a probability. "
         "Supplier and inventory layers are synthetic and labelled; shipment data is real DataCo.")
