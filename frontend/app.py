"""SupplyChain Sentinel AI - Streamlit dashboard.

Run:  streamlit run frontend/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from frontend import theme
from frontend.bootstrap import ensure_runtime

# first-run setup: expand the committed database, rebuild the retrieval index if needed
ensure_runtime()

from frontend.views import (
    anomalies, assistant_page, decisions, executive, inventory, models_page, shipments, suppliers,
)

PAGES = {
    "Executive Overview": executive.render,
    "Supplier Intelligence": suppliers.render,
    "Shipment Monitoring": shipments.render,
    "Inventory Intelligence": inventory.render,
    "Anomaly Monitoring": anomalies.render,
    "Decision & Optimization": decisions.render,
    "AI Supply Chain Assistant": assistant_page.render,
    "Model Performance": models_page.render,
}


def main() -> None:
    st.set_page_config(page_title="SupplyChain Sentinel AI", page_icon="SC", layout="wide",
                       initial_sidebar_state="expanded")
    theme.inject()

    with st.sidebar:
        st.markdown("### SupplyChain Sentinel AI")
        st.caption("Supply chain risk intelligence")
        # deep links: ?page=Supplier+Intelligence opens that page directly
        requested = st.query_params.get("page", "")
        index = list(PAGES).index(requested) if requested in PAGES else 0
        choice = st.radio("Navigation", list(PAGES), index=index, label_visibility="collapsed")
        st.markdown("---")
        st.caption("Data: DataCo Smart Supply Chain (real). Supplier and inventory layers are synthetic "
                   "and labelled. Models: shipment delay, supplier risk, demand forecast, anomaly detection.")
        st.caption("Refresh risk layer: `python -m src.risk.build_risk_scores`")

    PAGES[choice]()


main()
