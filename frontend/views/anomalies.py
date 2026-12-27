"""Page 5 - Anomaly Monitoring."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, AMBER, RED, kpi_row, note, section, style


@st.cache_data(ttl=120)
def _anomalies():
    df = loader.read_sql("SELECT entity_id, detected_on, score, method, reasons FROM anomalies ORDER BY score DESC")
    df["reasons"] = df["reasons"].apply(lambda r: json.loads(r) if isinstance(r, str) else (r or []))
    return df


def render() -> None:
    st.title("Anomaly Monitoring")
    st.caption("Unusual shipment cost, quantity, transit time and margin records. Flags are for review, never fraud.")

    df = _anomalies()
    kpi_row([
        ("Records for review", f"{len(df):,}", "top ensemble scores"),
        ("Detectors", "3", "Isolation Forest, LOF, robust z-score"),
        ("Mean score", f"{df['score'].mean():.3f}" if not df.empty else "-", "ensemble"),
        ("Top driver", (df['reasons'].explode().apply(lambda r: r.get('label')).mode().iloc[0]
                        if not df.empty else "-"), "most frequent deviating feature"),
    ])

    left, right = st.columns([2, 3])
    with left:
        section("Score distribution")
        fig = px.histogram(df, x="score", nbins=40, color_discrete_sequence=[ACCENT])
        st.plotly_chart(style(fig), width="stretch")
    with right:
        section("Deviating features among flagged records")
        exploded = df.explode("reasons").dropna(subset=["reasons"])
        if not exploded.empty:
            counts = (exploded["reasons"].apply(lambda r: r.get("label")).value_counts().head(8)
                      .reset_index())
            counts.columns = ["feature", "count"]
            fig = px.bar(counts, x="count", y="feature", orientation="h", color_discrete_sequence=[AMBER])
            st.plotly_chart(style(fig), width="stretch")

    section("Investigation detail")
    st.dataframe(df[["entity_id", "detected_on", "score", "method"]].head(40),
                 width="stretch", hide_index=True, height=240)
    if not df.empty:
        pick = st.selectbox("Inspect a flagged record", df["entity_id"].head(60).tolist())
        row = df[df.entity_id == pick].iloc[0]
        st.write(f"Shipment {pick}, detected {row.detected_on}, ensemble score {row.score:.3f}")
        if row.reasons:
            st.dataframe(pd.DataFrame(row.reasons), width="stretch", hide_index=True)
        else:
            st.info("No single feature crossed the explanation threshold for this record.")
    note("No ground-truth anomaly labels exist in the source data, so detector quality is measured on a "
         "controlled injected scenario (see Model Performance). Nothing here is labelled fraud.")
