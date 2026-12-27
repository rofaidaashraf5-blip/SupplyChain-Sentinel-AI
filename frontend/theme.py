"""Shared visual language for the dashboard: navy / slate, consistent spacing."""
from __future__ import annotations

import streamlit as st

NAVY = "#0b1622"
SLATE = "#1b2735"
CARD = "#16212e"
BORDER = "#26364a"
TEXT = "#e8eef6"
MUTED = "#93a4b8"
ACCENT = "#3b82f6"
ACCENT_2 = "#22d3ee"
AMBER = "#f59e0b"
RED = "#ef4444"
GREEN = "#10b981"

PLOT_TEMPLATE = "plotly_dark"
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
)

CSS = f"""
<style>
  .stApp {{ background: {NAVY}; color: {TEXT}; }}
  section[data-testid="stSidebar"] {{ background: {SLATE}; border-right: 1px solid {BORDER}; }}
  h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}
  .kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 16px 18px; }}
  .kpi .label {{ color: {MUTED}; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
  .kpi .value {{ color: {TEXT}; font-size: 26px; font-weight: 600; margin-top: 6px; }}
  .kpi .delta {{ color: {MUTED}; font-size: 12px; margin-top: 4px; }}
  .section {{ color: {MUTED}; font-size: 12px; text-transform: uppercase; letter-spacing: .08em;
              margin: 18px 0 6px 0; }}
  .note {{ background: rgba(59,130,246,.08); border-left: 3px solid {ACCENT}; padding: 10px 14px;
           border-radius: 6px; color: {MUTED}; font-size: 13px; }}
  .warn {{ background: rgba(245,158,11,.08); border-left: 3px solid {AMBER}; padding: 10px 14px;
           border-radius: 6px; color: {MUTED}; font-size: 13px; }}
  div[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 8px; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi(label: str, value: str, delta: str = "") -> str:
    return (f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value">{value}</div>'
            f'<div class="delta">{delta}</div></div>')


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.markdown(kpi(label, value, delta), unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def warn(text: str) -> None:
    st.markdown(f'<div class="warn">{text}</div>', unsafe_allow_html=True)


def style(fig):
    fig.update_layout(**PLOT_LAYOUT, template=PLOT_TEMPLATE, height=340)
    return fig
