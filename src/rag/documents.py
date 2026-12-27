"""Builds the retrieval corpus from the live database and the model reports.

Every document is generated from stored records - nothing is hand-written prose
about numbers. Each document carries a `ref` (table + key) so an answer can cite
the record it came from.
"""
from __future__ import annotations

import json

import pandas as pd

from src.data.db import read_sql
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("rag.docs")

POLICY_DOCS = [
    ("policy/risk-thresholds",
     "Risk thresholds and escalation policy",
     "The combined risk index is a weighted heuristic over three model outputs: supplier disruption "
     "probability (40%), shipment delay probability (35%) and inventory stockout probability (25%). "
     "It is an index, not a probability. Categories: below 0.20 low, 0.20-0.35 medium, 0.35-0.55 high, "
     "0.55 and above critical. High and critical entities raise alerts. Critical suppliers require a "
     "sourcing review within 5 business days; high suppliers within 15 business days."),
    ("policy/sourcing",
     "Sourcing and allocation policy",
     "No single supplier may take more than 65% of an order. If a supplier is used it receives at least "
     "10% of the order. Suppliers with a defect rate above 10% or a disruption probability above 0.85 are "
     "excluded from allocation. Alternative suppliers are compared on reliability, quality, lead time, "
     "purchasing cost and capacity, under four scenarios: lowest cost, lowest risk, fastest delivery and "
     "balanced."),
    ("policy/anomaly",
     "Anomaly review policy",
     "Anomaly flags are records for review, never accusations. Each flag lists the deviating features and "
     "their robust z-scores. A reviewer confirms or dismisses the flag; confirmed cases are recorded as "
     "process issues, not fraud, unless an investigation establishes otherwise."),
]


def _supplier_docs() -> list[dict]:
    sup = read_sql("SELECT * FROM suppliers")
    risk = pd.read_csv(settings.models_dir / "supplier_risk_latest.csv")[["supplier_id", "risk_probability"]]
    scores = read_sql("SELECT entity_id, combined_score, risk_category, supplier_component, "
                      "shipment_component, inventory_component FROM risk_scores WHERE entity_type='supplier'")
    panel = read_sql("""
        SELECT supplier_id, month, on_time_rate, defect_rate, avg_lead_time_days, lead_time_std_days,
               fill_rate, capacity_utilisation, disruption_events
        FROM supplier_monthly WHERE month = (SELECT MAX(month) FROM supplier_monthly)
    """)
    df = (sup.merge(risk, on="supplier_id", how="left")
             .merge(scores, left_on="supplier_id", right_on="entity_id", how="left")
             .merge(panel, on="supplier_id", how="left"))
    docs = []
    for r in df.itertuples(index=False):
        text = (
            f"Supplier {r.supplier_id} {r.name} supplies {r.category} from {r.country} ({r.region}), "
            f"tier {r.tier}, capacity {r.capacity_units_month} units per month, promised lead time "
            f"{r.lead_time_days_promised:.0f} days, cost index {r.unit_cost_index:.2f} (1.00 = market average), "
            f"{r.years_active:.1f} years active, certifications: {r.quality_certifications or 'none'}. "
            f"Latest month {r.month}: on-time rate {r.on_time_rate:.1%}, "
            f"defect rate {r.defect_rate:.2%}, average lead time {r.avg_lead_time_days:.1f} days "
            f"(std {r.lead_time_std_days:.1f}), fill rate {r.fill_rate:.1%}, capacity utilisation "
            f"{r.capacity_utilisation:.0%}, {r.disruption_events} disruption events. "
            f"Predicted disruption probability next month {r.risk_probability:.2f}; combined risk index "
            f"{r.combined_score:.2f} ({r.risk_category}); components supplier {r.supplier_component:.2f}, "
            f"shipment {r.shipment_component:.2f}, inventory {r.inventory_component:.2f}. "
            f"Data source: the supplier performance panel is synthetic and labelled."
        )
        docs.append({"id": f"supplier/{r.supplier_id}", "type": "supplier",
                     "ref": {"table": "suppliers", "key": r.supplier_id}, "text": text})
    return docs


def _inventory_docs() -> list[dict]:
    inv = pd.read_csv(settings.models_dir / "inventory_risk.csv")
    docs = []
    for r in inv.itertuples(index=False):
        text = (
            f"Product {r.product_card_id} {r.name} ({r.category}): on hand {r.on_hand} units, "
            f"in transit {r.in_transit}, supplier lead time {r.lead_time_days} days. Forecast demand over "
            f"the lead time {r.forecast_lead_time_demand:.0f} units, stockout probability "
            f"{r.stockout_probability:.1%}, weeks of cover {r.coverage_weeks:.1f}, recommended reorder "
            f"{r.recommended_reorder_units} units at unit cost {r.unit_cost:.2f}. "
            f"Inventory levels are simulated on top of real demand and labelled synthetic."
        )
        docs.append({"id": f"product/{r.product_card_id}", "type": "inventory",
                     "ref": {"table": "inventory_snapshots", "key": str(r.product_card_id)}, "text": text})
    return docs


def _model_docs() -> list[dict]:
    docs = []
    for path in sorted(settings.reports_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            rep = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(rep, dict) or "task" not in rep:
            continue
        task = rep.get("task", path.stem)
        if task == "shipment_delay_prediction":
            best = rep.get("best_classifier")
            m = rep.get("classification", {}).get(best, {}).get("test", {})
            text = (f"Model card: shipment delay classifier. Task {task}. Best model {best}. "
                    f"Test PR-AUC {m.get('pr_auc')}, ROC-AUC {m.get('roc_auc')}, precision {m.get('precision')}, "
                    f"recall {m.get('recall')} at a threshold flagging the riskiest 20% of shipments. "
                    f"Trained on real DataCo data with a chronological split, calibration on validation. "
                    f"Limitation: late delivery in this dataset is dominated by shipping mode; the "
                    f"shipping-mode-only baseline scores PR-AUC "
                    f"{rep.get('baseline_shipping_mode_only', {}).get('pr_auc')}.")
        elif task == "supplier_disruption_risk":
            best = rep.get("best_model")
            m = rep.get("models", {}).get(best, {}).get("test", {})
            text = (f"Model card: supplier disruption risk. Best model {best}. ROC-AUC {m.get('roc_auc')}, "
                    f"PR-AUC {m.get('pr_auc')} against a base rate of {rep.get('base_rate_test')}. "
                    f"Trained on a synthetic supplier panel because the public dataset has no supplier id; "
                    f"the generator includes an unobservable fragility term, so metrics are not perfect by design.")
        elif task == "demand_forecasting_and_inventory_risk":
            rows = rep.get("aggregate", [])
            table = "; ".join(f"{r['model']} mean MAE {r['mean_mae']} pooled WAPE {r['pooled_wape']}" for r in rows)
            text = (f"Model card: demand forecasting. Best model {rep.get('best_model')}. Out-of-sample on the "
                    f"final 12 weeks per product. {table}. Simple moving average beats ARIMA and gradient "
                    f"boosting on these noisy weekly series.")
        elif task == "anomaly_detection":
            ce = rep.get("controlled_evaluation", {})
            text = ("Model card: anomaly detection. " + "; ".join(
                f"{k} precision@K {v['precision_at_k']} vs {v['random_baseline_precision']} random"
                for k, v in ce.items()) +
                ". Evaluated on a controlled injected scenario because no ground-truth labels exist. "
                "Flags are records for review, never fraud.")
        else:
            text = f"Model card: {task}."
        docs.append({"id": f"model/{path.stem}", "type": "model_card",
                     "ref": {"table": "model_reports", "key": path.name}, "text": text})
    return docs


def _kpi_doc() -> list[dict]:
    kpi = read_sql("""
        SELECT COUNT(*) AS shipments, SUM(is_late) AS late_shipments, AVG(is_late) AS late_rate,
               COUNT(DISTINCT order_id) AS orders, COUNT(DISTINCT product_card_id) AS products
        FROM shipments
    """).iloc[0]
    alerts = read_sql("SELECT severity, COUNT(*) n FROM alerts GROUP BY severity")
    suppliers = read_sql("SELECT risk_category, COUNT(*) n FROM risk_scores WHERE entity_type='supplier' GROUP BY 1")
    text = (f"Network overview as of the latest refresh: {int(kpi.shipments)} shipment records across "
            f"{int(kpi.orders)} orders and {int(kpi.products)} products; {int(kpi.late_shipments)} late "
            f"({kpi.late_rate:.1%}). Supplier risk mix: "
            + ", ".join(f"{r.risk_category} {int(r.n)}" for r in suppliers.itertuples()) +
            ". Alerts open: " + ", ".join(f"{r.severity} {int(r.n)}" for r in alerts.itertuples()) + ".")
    return [{"id": "overview/network", "type": "kpi",
             "ref": {"table": "shipments", "key": "aggregate"}, "text": text}]


def build_corpus() -> list[dict]:
    docs = []
    docs += [{"id": pid, "type": "policy", "ref": {"table": "policy", "key": pid}, "text": f"{title}. {body}"}
             for pid, title, body in POLICY_DOCS]
    docs += _kpi_doc()
    docs += _supplier_docs()
    docs += _inventory_docs()
    docs += _model_docs()
    log.info("corpus built: %s documents", len(docs))
    return docs


def main() -> dict:
    docs = build_corpus()
    (settings.models_dir / "rag_corpus.json").write_text(json.dumps(docs, indent=2))
    print({"documents": len(docs), "by_type": pd.Series([d["type"] for d in docs]).value_counts().to_dict()})
    return {"documents": len(docs)}


if __name__ == "__main__":
    main()
