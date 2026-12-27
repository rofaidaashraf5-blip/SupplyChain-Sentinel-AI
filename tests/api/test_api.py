"""API contract tests against the FastAPI app."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "shipment_delay" in body["models_loaded"]


def test_root(client):
    assert client.get("/").json()["service"] == "SupplyChain Sentinel AI"


def test_kpis(client):
    body = client.get("/api/v1/overview/kpis").json()
    assert body["shipments"] > 100000
    assert 0 <= body["late_rate"] <= 1


def test_suppliers_list_and_detail(client):
    rows = client.get("/api/v1/suppliers?limit=5").json()
    assert len(rows) == 5
    assert rows[0]["combined_score"] >= rows[-1]["combined_score"]
    detail = client.get(f"/api/v1/suppliers/{rows[0]['supplier_id']}")
    assert detail.status_code == 200
    assert detail.json()["history"]


def test_supplier_not_found(client):
    assert client.get("/api/v1/suppliers/SUP-999").status_code == 404


def test_delay_prediction_endpoint(client):
    payload = {"shipping_mode": "First Class", "category": "Cleats", "market": "Europe",
               "region": "Western Europe", "quantity": 3, "unit_price": 120.0,
               "discount_rate": 0.05, "days_scheduled": 1, "item_count": 2}
    r = client.post("/api/v1/shipments/delay-prediction", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["delay_probability"] <= 1
    assert body["predicted_late"] in (True, False)


def test_delay_prediction_validation_error(client):
    r = client.post("/api/v1/shipments/delay-prediction", json={"shipping_mode": "Warp"})
    assert r.status_code == 422


def test_inventory_endpoints(client):
    rows = client.get("/api/v1/inventory/critical?limit=3").json()
    assert len(rows) == 3
    assert all(0 <= r["stockout_probability"] <= 1 for r in rows)


def test_anomalies_endpoint(client):
    rows = client.get("/api/v1/anomalies?limit=3").json()
    assert len(rows) == 3
    assert isinstance(rows[0]["reasons"], list)


def test_recommendation_endpoint(client):
    r = client.post("/api/v1/decisions/recommend", json={"product_card_id": 365})
    assert r.status_code == 200
    body = r.json()
    assert len(body["scenarios"]) == 4
    assert body["scenarios"][0]["status"] in ("optimal", "feasible")


def test_recommendation_unknown_product(client):
    assert client.post("/api/v1/decisions/recommend", json={"product_card_id": 999999}).status_code == 404


def test_assistant_endpoint(client):
    r = client.post("/api/v1/assistant/query", json={"question": "Which suppliers are highest risk?"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "top_risk_suppliers"
    assert body["facts"]["suppliers"]
    assert body["llm_used"] is False


def test_model_performance_endpoint(client):
    body = client.get("/api/v1/models/performance").json()
    assert "shipment_delay" in body and "supplier_risk" in body
