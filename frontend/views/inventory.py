"""Page 4 - Inventory Intelligence."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, AMBER, GREEN, RED, kpi_row, note, section, style
from src.utils.config import settings


@st.cache_data(ttl=120)
def _inventory():
    return loader.inventory_risk()


@st.cache_data(ttl=120)
def _forecasts():
    return json.loads((settings.models_dir / "forecast_next12w.json").read_text())


def render() -> None:
    st.title("Inventory Intelligence")
    st.caption("Demand forecasts, stockout risk, coverage and reorder recommendations.")

    inv = _inventory()
    critical = inv[(inv["stockout_probability"] >= 0.35) |
                   (inv.get("coverage_below_lead_time", pd.Series(0, index=inv.index)) == 1)]
    kpi_row([
        ("Products scored", str(len(inv)), "top-40 by volume"),
        ("Critical", str(len(critical)), "stockout risk or cover below lead time"),
        ("Median weeks of cover", f"{inv['coverage_weeks'].median():.1f}", "on hand / weekly forecast"),
        ("Units to reorder", f"{int(inv['recommended_reorder_units'].sum()):,}", "across all products"),
    ])

    left, right = st.columns([3, 2])
    with left:
        section("Forecast for a product (12-week horizon)")
        fc = _forecasts()
        pid = st.selectbox("Product", sorted(fc.keys(), key=lambda k: int(k)),
                           format_func=lambda k: f"{k} - {inv.loc[inv.product_card_id == int(k), 'name'].iloc[0]}"
                           if (inv.product_card_id == int(k)).any() else k)
        data = fc[pid]
        model = st.radio("Model", list(data.keys()), horizontal=True, index=0)
        fig = go.Figure(go.Bar(x=list(range(1, len(data[model]) + 1)), y=data[model], marker_color=ACCENT))
        fig.update_layout(title=f"{model} - next {len(data[model])} weeks", xaxis_title="week",
                          yaxis_title="units")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        section("Coverage vs lead time")
        plot_df = inv.assign(lead_weeks=inv["lead_time_days"] / 7)
        fig = px.scatter(plot_df, x="lead_weeks", y="coverage_weeks", size="on_hand",
                         color="stockout_probability", hover_name="name",
                         color_continuous_scale=["#1e3a5f", AMBER, RED])
        fig.add_shape(type="line", x0=0, y0=0, x1=plot_df["lead_weeks"].max(),
                      y1=plot_df["lead_weeks"].max(), line=dict(color=GREEN, dash="dash"))
        st.plotly_chart(style(fig), width="stretch")

    section("Critical inventory")
    cols = ["product_card_id", "name", "category", "on_hand", "in_transit", "lead_time_days",
            "forecast_lead_time_demand", "stockout_probability", "coverage_weeks", "recommended_reorder_units"]
    st.dataframe(inv.sort_values("stockout_probability", ascending=False)[cols].round(3).head(25),
                 width="stretch", hide_index=True, height=320)
    note("Demand is real (DataCo product-week series). Stock levels are simulated with an (s, S) policy and "
         "labelled synthetic. The best model on out-of-sample weeks is a 4-week moving average; see Model "
         "Performance for the full comparison.")
