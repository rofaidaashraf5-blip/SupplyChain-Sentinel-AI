"""Page 8 - Model Performance."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.services import loader
from frontend.theme import ACCENT, AMBER, GREEN, RED, note, section, style


def render() -> None:
    st.title("Model Performance")
    st.caption("Every number on this page is read from the training reports written by the training scripts.")

    reps = loader.reports()
    tabs = st.tabs(["Shipment delay", "Supplier risk", "Demand forecast", "Anomaly detection", "Limitations"])

    # ---------------- shipment delay
    with tabs[0]:
        sd = reps.get("shipment_delay", {})
        if not sd:
            st.info("Run `python -m src.models.train_shipment_delay all` first.")
        else:
            rows = []
            for name, res in sd.get("classification", {}).items():
                rows.append({"model": name, **{k: res["test"][k] for k in
                                               ("pr_auc", "roc_auc", "precision", "recall", "f1", "brier")},
                             "threshold": res["operating_threshold"]})
            df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
            st.dataframe(df.round(4), width="stretch", hide_index=True)
            st.caption(f"Selected model: {sd.get('best_classifier')}. Operating point: flag the riskiest "
                       f"20% of shipments; the threshold is chosen on validation, never on test.")

            c1, c2 = st.columns(2)
            with c1:
                best = sd.get("best_classifier")
                cm = sd.get("classification", {}).get(best, {}).get("test", {}).get("confusion_matrix")
                if cm:
                    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
                    fig = go.Figure(go.Heatmap(z=z, x=["pred 0", "pred 1"], y=["actual 0", "actual 1"],
                                               colorscale=[[0, "#16212e"], [1, ACCENT]], text=z,
                                               texttemplate="%{text}"))
                    fig.update_layout(title="Confusion matrix (test period)")
                    st.plotly_chart(style(fig), width="stretch")
            with c2:
                imp = sd.get("feature_importance_shap") or {}
                if imp:
                    imp_df = pd.DataFrame({"feature": list(imp)[:10], "mean_abs_shap": list(imp.values())[:10]})
                    fig = px.bar(imp_df.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h",
                                 color_discrete_sequence=[ACCENT])
                    fig.update_layout(title="TreeSHAP feature importance (XGBoost)")
                    st.plotly_chart(style(fig), width="stretch")

            base = sd.get("baseline_shipping_mode_only", {})
            if base:
                st.markdown(f"**Shipping-mode-only baseline:** PR-AUC {base.get('pr_auc')}, "
                            f"ROC-AUC {base.get('roc_auc')}. Model lift: PR-AUC "
                            f"{base.get('pr_auc_lift_over_mode')}, ROC-AUC {base.get('roc_auc_lift_over_mode')}.")
            reg = pd.DataFrame([{"model": k, **{m: v[m] for m in ("mae", "rmse", "r2", "wape")}}
                                for k, v in sd.get("regression", {}).items()])
            if not reg.empty:
                section("Expected delivery days (regression)")
                st.dataframe(reg.sort_values("mae").round(4), width="stretch", hide_index=True)
            curve = sd.get("classification", {}).get(sd.get("best_classifier"), {}).get("calibration_curve")
            if curve:
                section("Calibration (isotonic, fitted on validation)")
                cdf = pd.DataFrame(curve)
                fig = px.line(cdf, x="mean_predicted", y="observed_rate", markers=True)
                fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=GREEN, dash="dash"))
                st.plotly_chart(style(fig), width="stretch")

    # ---------------- supplier risk
    with tabs[1]:
        sr = reps.get("supplier_risk", {})
        if not sr:
            st.info("Run `python -m src.models.train_supplier_risk` first.")
        else:
            rows = [{"model": k, **{m: v["test"][m] for m in ("roc_auc", "pr_auc", "precision", "recall", "f1", "brier")},
                     "validation_pr_auc": v.get("validation", {}).get("pr_auc")}
                    for k, v in sr.get("models", {}).items()]
            st.dataframe(pd.DataFrame(rows).sort_values("validation_pr_auc", ascending=False).round(4),
                         width="stretch", hide_index=True)
            st.caption(f"Base rate in the test period: {sr.get('base_rate_test')}. Data: synthetic supplier "
                       f"panel (labelled), because the public dataset has no supplier identifier.")
            imp = sr.get("feature_importance_shap") or {}
            if imp:
                imp_df = pd.DataFrame({"feature": list(imp)[:10], "mean_abs_shap": list(imp.values())[:10]})
                fig = px.bar(imp_df.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h",
                             color_discrete_sequence=[AMBER])
                st.plotly_chart(style(fig), width="stretch")

    # ---------------- demand
    with tabs[2]:
        df = reps.get("demand_forecast", {})
        if not df:
            st.info("Run `python -m src.models.train_demand_forecast` first.")
        else:
            agg = pd.DataFrame(df.get("aggregate", []))
            st.dataframe(agg.round(4), width="stretch", hide_index=True)
            fig = px.bar(agg, x="model", y="mean_mae", color="model")
            fig.update_layout(showlegend=False, title="Mean MAE by model (12-week holdout)")
            st.plotly_chart(style(fig), width="stretch")
            st.caption(f"Series: {df.get('series', {}).get('products')} products, "
                       f"{df.get('series', {}).get('weeks')} weeks, demand truncated at "
                       f"{df.get('series', {}).get('demand_end_used')} because volume collapses afterwards.")

    # ---------------- anomaly
    with tabs[3]:
        ad = reps.get("anomaly_detection", {})
        if not ad:
            st.info("Run `python -m src.models.train_anomaly` first.")
        else:
            ce = pd.DataFrame([{"detector": k, **v} for k, v in ad.get("controlled_evaluation", {}).items()])
            st.dataframe(ce.round(4), width="stretch", hide_index=True)
            fig = px.bar(ce, x="detector", y="precision_at_k", color="detector")
            fig.add_hline(y=ce["random_baseline_precision"].iloc[0], line_dash="dash", line_color=RED,
                          annotation_text="random baseline")
            fig.update_layout(showlegend=False, title="Precision@K on the injected scenario")
            st.plotly_chart(style(fig), width="stretch")

    # ---------------- limitations
    with tabs[4]:
        st.markdown(
            "- **Supplier and inventory layers are synthetic.** The public DataCo dataset has no supplier "
            "identifier, inventory levels, purchase cost or supplier lead times, so those layers are generated "
            "by a documented process and labelled everywhere they appear.\n"
            "- **Late delivery is dominated by shipping mode** in this dataset (First Class 95.3% late vs "
            "Standard 38.1%), so the shipping-mode-only baseline is reported next to every model.\n"
            "- **Demand volume collapses after 2017-09**, so forecasting and the inventory simulation stop there.\n"
            "- **No ground-truth anomaly labels** exist; detector quality is measured on a controlled injected "
            "scenario and flags are records for review, never fraud.\n"
            "- **The combined risk index is a heuristic**, not a probability: it blends calibrated model "
            "outputs with fixed business weights and thresholds.\n"
            "- **No LLM key is required.** Without one the assistant answers from computed facts with a "
            "deterministic template; with one, any answer containing a number not present in the facts is rejected."
        )
    note("Model artifacts live in models/, reports in models/reports/. Retraining commands are in the README.")
