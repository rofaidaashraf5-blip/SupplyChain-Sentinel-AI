"""RAG retrieval and the assistant's grounding guard."""
from __future__ import annotations

from src.rag.assistant import SupplyChainAssistant, classify
from src.rag.retriever import RAGIndex


def test_intent_classification():
    assert classify("Which suppliers are highest risk?") == "top_risk_suppliers"
    assert classify("Which shipments will be late?") == "delayed_shipments"
    assert classify("stockout risk next month") == "stockout_risk"
    assert classify("best alternative supplier for product 365") == "alternatives"
    assert classify("why did SUP-020 risk increase") == "explain_supplier_risk"
    assert classify("what should procurement do next") == "actions"


def test_index_builds_and_retrieves():
    docs = [
        {"id": "a", "type": "supplier", "ref": {"table": "t", "key": "1"},
         "text": "supplier risk disruption probability high lead time volatility"},
        {"id": "b", "type": "inventory", "ref": {"table": "t", "key": "2"},
         "text": "stockout probability reorder quantity inventory coverage"},
    ]
    idx = RAGIndex().build(docs)
    hits = idx.search("stockout reorder", k=1)
    assert hits and hits[0]["id"] == "b"
    assert hits[0]["score"] > 0


def test_assistant_answers_are_grounded():
    a = SupplyChainAssistant()
    res = a.answer("Which suppliers are highest risk?")
    assert res["intent"] == "top_risk_suppliers"
    assert res["grounding"] == "template"           # no LLM key in tests
    assert res["llm_used"] is False
    assert res["facts"]["suppliers"]
    assert res["references"]


def test_number_guard_rejects_invented_numbers():
    a = SupplyChainAssistant()
    facts = {"suppliers": [{"entity_id": "SUP-1", "combined_score": 0.42}]}
    text = "Supplier SUP-1 has a risk index of 0.42 and a 93% chance of failure."
    allowed = a._numbers(__import__("json").dumps(facts))
    invented = {n for n in a._numbers(text) if n not in allowed}
    assert "93" in invented


def test_every_answer_carries_caveats():
    a = SupplyChainAssistant()
    res = a.answer("Give me an overview")
    assert res["caveats"] and any("synthetic" in c.lower() for c in res["caveats"])
