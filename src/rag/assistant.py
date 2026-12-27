"""Grounded supply-chain assistant.

Flow for every question:
  1. classify the intent (rules, deterministic)
  2. compute the facts with SQL / model artifacts - never from prose
  3. retrieve supporting records with the RAG index
  4. compose an answer: deterministic template, optionally polished by an LLM
  5. verify that every number in the final answer appears in the computed facts;
     if not, discard the LLM text and return the template

That last step is why the assistant cannot invent a metric: the numbers are
computed before the text exists, and any number the model adds is rejected.
"""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd

from src.data.db import read_sql
from src.rag.llm import LLMClient
from src.rag.retriever import RAGIndex
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("assistant")

SYSTEM_PROMPT = (
    "You are a supply chain analyst assistant. Use ONLY the facts in the JSON provided. "
    "Never introduce a number that is not in the facts. Never invent suppliers, products, shipments "
    "or model results. Explain in clear business language, be concise (max 6 sentences), and mention "
    "uncertainty where the facts show it. If the facts are insufficient, say what is missing."
)


def classify(question: str) -> str:
    q = question.lower()
    if re.search(r"\bwhy\b.*(risk|increase|worse|drop)", q) or "explain" in q:
        return "explain_supplier_risk"
    if re.search(r"alternative|alternatives|other supplier|switch supplier|backup supplier", q):
        return "alternatives"
    if re.search(r"stockout|stock out|inventory|reorder|cover", q):
        return "stockout_risk"
    if re.search(r"shipment|shipments|late delivery|delayed shipment|delay", q):
        return "delayed_shipments"
    if re.search(r"what should|recommend|action|do next|procurement", q):
        return "actions"
    if re.search(r"supplier", q) and re.search(r"risk|risky|highest|worst", q):
        return "top_risk_suppliers"
    return "overview"


class SupplyChainAssistant:
    def __init__(self, index: RAGIndex | None = None, llm: LLMClient | None = None):
        self.index = index or RAGIndex.load()
        self.llm = llm or LLMClient()

    # ------------------------------------------------------------------ facts
    def _top_risk_suppliers(self, k: int = 5) -> dict:
        df = read_sql("""
            SELECT r.entity_id, s.name, s.category, s.country, r.combined_score, r.risk_category,
                   r.supplier_component, r.shipment_component, r.inventory_component
            FROM risk_scores r JOIN suppliers s ON s.supplier_id = r.entity_id
            WHERE r.entity_type = 'supplier' ORDER BY r.combined_score DESC LIMIT :k
        """, {"k": k})
        counts = read_sql("SELECT risk_category, COUNT(*) n FROM risk_scores WHERE entity_type='supplier' GROUP BY 1")
        return {"suppliers": df.round(4).to_dict("records"),
                "risk_mix": {r.risk_category: int(r.n) for r in counts.itertuples()}}

    def _delayed_shipments(self, k: int = 5) -> dict:
        from src.risk.scoring import shipment_risk_table

        ship = shipment_risk_table(days=120)
        if ship.empty:
            return {"error": "no recent shipments"}
        flagged = ship[ship["predicted_late"] == 1]
        top = ship.sort_values("delay_probability", ascending=False).head(k)
        by_mode = ship.groupby("shipping_mode")["delay_probability"].mean().round(4).to_dict()
        return {"recent_shipments": int(len(ship)), "predicted_late": int(len(flagged)),
                "late_share": round(float(len(flagged) / len(ship)), 4),
                "top_shipments": top[["shipment_id", "category", "market", "shipping_mode",
                                      "delay_probability"]].round(4).to_dict("records"),
                "delay_probability_by_mode": by_mode,
                "window": "last 120 days of the dataset (2017-10-04 to 2018-01-31)"}

    def _stockout_risk(self, k: int = 5) -> dict:
        inv = pd.read_csv(settings.models_dir / "inventory_risk.csv")
        top = inv.sort_values("stockout_probability", ascending=False).head(k)
        return {"products_at_risk": top[["product_card_id", "name", "category", "on_hand", "in_transit",
                                         "forecast_lead_time_demand", "stockout_probability", "coverage_weeks",
                                         "recommended_reorder_units"]].round(4).to_dict("records"),
                "products_scored": int(len(inv)),
                "critical_rule": "stockout probability >= 0.35 or weeks of cover below lead time"}

    def _explain_supplier_risk(self, question: str) -> dict:
        m = re.search(r"SUP-\d{3}", question.upper())
        supplier_id = m.group(0) if m else None
        if not supplier_id:
            top = self._top_risk_suppliers(1)
            if not top["suppliers"]:
                return {"error": "no supplier risk scores available"}
            supplier_id = top["suppliers"][0]["entity_id"]
        hist = read_sql("""
            SELECT month, on_time_rate, defect_rate, avg_lead_time_days, lead_time_std_days, fill_rate,
                   capacity_utilisation, price_index, disruption_next_month
            FROM supplier_monthly WHERE supplier_id = :s ORDER BY month DESC LIMIT 6
        """, {"s": supplier_id})
        score = read_sql("SELECT * FROM risk_scores WHERE entity_type='supplier' AND entity_id=:s",
                         {"s": supplier_id})
        comps = json.loads(score.iloc[0]["components"]) if not score.empty else {}
        hist = hist.iloc[::-1]
        deltas = {}
        if len(hist) >= 2:
            first, last = hist.iloc[0], hist.iloc[-1]
            deltas = {
                "on_time_rate_change": round(float(last["on_time_rate"] - first["on_time_rate"]), 4),
                "defect_rate_change": round(float(last["defect_rate"] - first["defect_rate"]), 4),
                "lead_time_std_change": round(float(last["lead_time_std_days"] - first["lead_time_std_days"]), 4),
                "price_index_change": round(float(last["price_index"] - first["price_index"]), 4),
            }
        return {"supplier_id": supplier_id, "history": hist.round(4).to_dict("records"),
                "changes_over_6_months": deltas,
                "components": {k: v for k, v in comps.items() if k != "thresholds"},
                "combined_score": float(score.iloc[0]["combined_score"]) if not score.empty else None,
                "risk_category": str(score.iloc[0]["risk_category"]) if not score.empty else None}

    def _alternatives(self, question: str) -> dict:
        from src.optimization.recommender import recommend

        m = re.search(r"\b(\d{1,4})\b", question)
        pid = int(m.group(1)) if m else None
        if pid is None:
            top = pd.read_csv(settings.models_dir / "inventory_risk.csv").sort_values(
                "stockout_probability", ascending=False).head(1)
            pid = int(top.iloc[0]["product_card_id"])
        res = recommend(pid)
        if "error" in res:
            return {"error": res["error"], "product_card_id": pid}
        return {"product": res["product"], "demand": res["demand"],
                "scenarios": [{k: s[k] for k in ("scenario", "status", "suppliers_used", "total_cost_index",
                                                 "expected_risk", "expected_lead_time", "hhi")}
                              for s in res["scenarios"]],
                "best_balanced": next((s for s in res["scenarios"] if s["scenario"] == "balanced"), None),
                "constraints": res["constraints"]}

    def _overview(self) -> dict:
        kpi = read_sql("""
            SELECT COUNT(*) shipments, AVG(is_late) late_rate, COUNT(DISTINCT order_id) orders
            FROM shipments
        """).iloc[0]
        alerts = read_sql("SELECT severity, COUNT(*) n FROM alerts GROUP BY severity")
        return {"shipments": int(kpi.shipments), "orders": int(kpi.orders),
                "late_rate": round(float(kpi.late_rate), 4),
                "alerts": {r.severity: int(r.n) for r in alerts.itertuples()},
                "top_suppliers": self._top_risk_suppliers(3)["suppliers"]}

    def _facts(self, intent: str, question: str) -> dict:
        if intent == "top_risk_suppliers":
            return self._top_risk_suppliers()
        if intent == "delayed_shipments":
            return self._delayed_shipments()
        if intent == "stockout_risk":
            return self._stockout_risk()
        if intent == "explain_supplier_risk":
            return self._explain_supplier_risk(question)
        if intent == "alternatives":
            return self._alternatives(question)
        if intent == "actions":
            return {"suppliers": self._top_risk_suppliers(3)["suppliers"],
                    "inventory": self._stockout_risk(3)["products_at_risk"],
                    "policy": "Critical suppliers: sourcing review within 5 business days; high within 15."}
        return self._overview()

    # ------------------------------------------------------------------ text
    def _template(self, intent: str, facts: dict) -> str:
        if intent == "top_risk_suppliers":
            rows = facts.get("suppliers", [])
            if not rows:
                return "No supplier risk scores are available yet. Run the risk build first."
            lines = [f"{i+1}. {r['entity_id']} {r['name']} ({r['category']}, {r['country']}) - risk index "
                     f"{r['combined_score']:.2f} ({r['risk_category']}), predicted disruption probability "
                     f"{r['supplier_component']:.2f}." for i, r in enumerate(rows)]
            mix = ", ".join(f"{k} {v}" for k, v in facts.get("risk_mix", {}).items())
            return ("Highest-risk suppliers right now:\n" + "\n".join(lines) +
                    f"\nSupplier risk mix: {mix}. The index blends supplier, shipment and inventory signals; "
                    "it is a prioritisation score, not a probability.")
        if intent == "delayed_shipments":
            if "error" in facts:
                return facts["error"]
            modes = ", ".join(f"{k} {v:.2f}" for k, v in facts["delay_probability_by_mode"].items())
            lines = [f"{r['shipment_id']} - {r['category']} / {r['market']} / {r['shipping_mode']}: delay "
                     f"probability {r['delay_probability']:.2f}" for r in facts["top_shipments"]]
            return (f"{facts['predicted_late']} of {facts['recent_shipments']} shipments in the last 120 days "
                    f"({facts['late_share']:.1%}) are predicted late. Mean delay probability by shipping mode: "
                    f"{modes}. Highest-risk shipments:\n" + "\n".join(lines))
        if intent == "stockout_risk":
            rows = facts.get("products_at_risk", [])
            lines = [f"{r['name']} ({r['category']}): stockout probability {r['stockout_probability']:.1%}, "
                     f"{r['coverage_weeks']:.1f} weeks of cover, reorder {r['recommended_reorder_units']} units"
                     for r in rows]
            return ("Inventory risk from the demand forecast:\n" + "\n".join(lines) +
                    f"\n{facts['products_scored']} products scored; critical rule: {facts['critical_rule']}.")
        if intent == "explain_supplier_risk":
            if "error" in facts:
                return facts["error"]
            d = facts.get("changes_over_6_months", {})
            comp = facts.get("components", {})
            return (f"Supplier {facts['supplier_id']} has a combined risk index of "
                    f"{facts.get('combined_score')} ({facts.get('risk_category')}). Over the last 6 months the "
                    f"on-time rate moved {d.get('on_time_rate_change')}, the defect rate {d.get('defect_rate_change')}, "
                    f"lead-time volatility {d.get('lead_time_std_change')} and the price index "
                    f"{d.get('price_index_change')}. Component scores: supplier "
                    f"{comp.get('supplier', {}).get('value')}, shipment {comp.get('shipment', {}).get('value')}, "
                    f"inventory {comp.get('inventory', {}).get('value')}. The supplier component is a calibrated "
                    "disruption probability; the others are aggregated model signals for its category.")
        if intent == "alternatives":
            if "error" in facts:
                return facts["error"]
            lines = [f"{s['scenario']}: {s['suppliers_used']} supplier(s), cost index {s['total_cost_index']}, "
                     f"expected risk {s['expected_risk']}, lead time {s['expected_lead_time']} days"
                     for s in facts["scenarios"]]
            allocs = (facts.get("best_balanced") or {}).get("allocations", [])
            detail = "; ".join(f"{a['name']} {a['units']} units ({a['share']:.0%})" for a in allocs)
            return (f"For {facts['product']['name']} ({facts['product']['category']}) with demand "
                    f"{facts['demand']} units, the allocation scenarios are:\n" + "\n".join(lines) +
                    (f"\nBalanced plan: {detail}." if detail else ""))
        if intent == "actions":
            sup = facts.get("suppliers", [])
            inv = facts.get("inventory", [])
            first = (f"Start with {sup[0]['entity_id']} {sup[0]['name']} (risk index "
                     f"{sup[0]['combined_score']:.2f}) - dual-source its next order." if sup else "")
            second = (f" Reorder {inv[0]['recommended_reorder_units']} units of {inv[0]['name']} "
                      f"(stockout probability {inv[0]['stockout_probability']:.1%})." if inv else "")
            return first + second + " " + facts.get("policy", "")
        alerts = facts.get("alerts", {})
        return (f"The platform currently covers {facts.get('shipments')} shipment records and "
                f"{facts.get('orders')} orders, with a {facts.get('late_rate', 0):.1%} late rate. Open alerts: "
                f"{', '.join(f'{k} {v}' for k, v in alerts.items()) or 'none'}. "
                f"Highest-risk supplier: {facts['top_suppliers'][0]['entity_id']} "
                f"({facts['top_suppliers'][0]['combined_score']:.2f})." if facts.get("top_suppliers") else
                "No risk scores are available yet.")

    @staticmethod
    def _numbers(text: str) -> set[str]:
        return set(re.findall(r"\d+(?:\.\d+)?", text))

    def answer(self, question: str, k: int = 5) -> dict:
        intent = classify(question)
        facts = self._facts(intent, question)
        docs = self.index.search(question, k=k)
        template = self._template(intent, facts)

        answer, llm_used, grounding = template, False, "template"
        if self.llm.available:
            allowed = self._numbers(json.dumps(facts, default=str))
            user_prompt = (f"Question: {question}\n\nFacts (JSON):\n{json.dumps(facts, indent=2, default=str)}\n\n"
                           f"Supporting documents:\n" +
                           "\n".join(f"- {d['id']}: {d['text'][:400]}" for d in docs))
            text = self.llm.complete(SYSTEM_PROMPT, user_prompt)
            if text:
                invented = {n for n in self._numbers(text) if n not in allowed}
                if not invented:
                    answer, llm_used, grounding = text, True, "llm_verified_against_facts"
                else:
                    grounding = f"llm_rejected_invented_numbers:{sorted(invented)[:5]}"
                    log.warning("LLM answer rejected: numbers not in facts %s", sorted(invented)[:5])

        return {
            "question": question,
            "intent": intent,
            "answer": answer,
            "facts": facts,
            "references": [{"id": d["id"], "ref": d["ref"], "score": d["score"]} for d in docs],
            "llm_provider": self.llm.provider,
            "llm_used": llm_used,
            "grounding": grounding,
            "data_as_of": str(date.today()),
            "caveats": [
                "Supplier performance and inventory levels are synthetic and labelled.",
                "Delay probabilities are model outputs, not certainties; the delay model is limited by "
                "shipping-mode dominance in the source data.",
            ],
        }


def main() -> dict:
    a = SupplyChainAssistant()
    questions = [
        "Which suppliers are highest risk?",
        "Which shipments are likely to be late?",
        "What is the stockout risk next month?",
        "Why did SUP-020 risk increase?",
        "What is the best alternative supplier for product 365?",
        "What should procurement do next?",
        "Give me an overview of the supply chain",
    ]
    out = []
    for q in questions:
        r = a.answer(q)
        out.append({"q": q, "intent": r["intent"], "llm_used": r["llm_used"], "grounding": r["grounding"],
                    "answer": r["answer"][:400]})
        print("=" * 80)
        print(q, "->", r["intent"], "| llm_used:", r["llm_used"], "|", r["grounding"])
        print(r["answer"][:500])
    (settings.reports_dir / "assistant_demo.json").write_text(json.dumps(out, indent=2))
    return {"questions": len(out)}


if __name__ == "__main__":
    main()
