"""Page 3 - Shipment Monitoring."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, AMBER, RED, kpi_row, note, section, style


@st.cache_data(ttl=120)
def _shipments(days: int = 120):
    from src.risk.scoring import shipment_risk_table

    return shipment_risk_table(days=days)


def render() -> None:
    st.title("Shipment Monitoring")
    st.caption("Delay predictions for recent shipments, with the operating point used by the platform.")

    ship = _shipments()
    if ship.empty:
        st.warning("No recent shipments found.")
        return

    c1, c2, c3 = st.columns(3)
    modes = c1.multiselect("Shipping mode", sorted(ship["shipping_mode"].unique()),
                           default=sorted(ship["shipping_mode"].unique()))
    cats = c2.multiselect("Category", sorted(ship["category"].unique())[:30], default=None)
    markets = c3.multiselect("Market", sorted(ship["market"].unique()), default=None)

    view = ship[ship["shipping_mode"].isin(modes)]
    if cats:
        view = view[view["category"].isin(cats)]
    if markets:
        view = view[view["market"].isin(markets)]

    flagged = int(view["predicted_late"].sum())
    kpi_row([
        ("Shipments in view", f"{len(view):,}", "last 120 days of the dataset"),
        ("Predicted late", f"{flagged:,}", f"{flagged / max(1, len(view)):.1%} of view"),
        ("Mean delay probability", f"{view['delay_probability'].mean():.3f}", "model output"),
        ("Actual late rate", f"{view['is_late'].mean():.1%}", "ground truth for comparison"),
    ])

    left, right = st.columns([3, 2])
    with left:
        section("Delay probability distribution")
        fig = px.histogram(view, x="delay_probability", nbins=40, color="is_late",
                           color_discrete_map={0: ACCENT, 1: RED},
                           labels={"is_late": "actually late"})
        st.plotly_chart(style(fig), width="stretch")
    with right:
        section("Mean delay probability by mode")
        by_mode = view.groupby("shipping_mode")["delay_probability"].mean().reset_index()
        fig = px.bar(by_mode, x="shipping_mode", y="delay_probability", color="delay_probability",
                     color_continuous_scale=["#1e3a5f", AMBER, RED])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style(fig), width="stretch")

    section("Highest-risk shipments")
    cols = ["shipment_id", "category", "market", "shipping_mode", "days_scheduled", "delay_probability",
            "predicted_late", "is_late"]
    st.dataframe(view.sort_values("delay_probability", ascending=False)[cols].head(60).round(4),
                 width="stretch", hide_index=True, height=360)
    note("Late delivery in the source data is dominated by shipping mode: the model is reported next to "
         "that baseline in Model Performance rather than presented as if it learned more than it did.")
