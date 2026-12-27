"""Supplier, shipment, inventory and anomaly endpoints."""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from backend.schemas.models import AnomalyRecord, DelayPrediction, InventoryRisk, ShipmentFeatures, SupplierRisk
from backend.services import loader
from src.data.db import read_sql
from src.utils.config import settings
from src.features.shipment_features import make_features

router = APIRouter(tags=["intelligence"])


@router.get("/api/v1/suppliers", response_model=list[SupplierRisk])
def list_suppliers(limit: int = Query(20, ge=1, le=200), category: str | None = None,
                   risk_category: str | None = None) -> list[SupplierRisk]:
    sql = """
        SELECT r.entity_id AS supplier_id, s.name, s.category, r.combined_score, r.risk_category,
               r.supplier_component, r.shipment_component, r.inventory_component
        FROM risk_scores r JOIN suppliers s ON s.supplier_id = r.entity_id
        WHERE r.entity_type = 'supplier'
    """
    params: dict = {}
    if category:
        sql += " AND s.category = :category"
        params["category"] = category
    if risk_category:
        sql += " AND r.risk_category = :rc"
        params["rc"] = risk_category
    sql += " ORDER BY r.combined_score DESC LIMIT :limit"
    params["limit"] = limit
    df = read_sql(sql, params)
    return [SupplierRisk(**{**r, "components": {}}) for r in df.round(4).to_dict("records")]


@router.get("/api/v1/suppliers/{supplier_id}")
def supplier_detail(supplier_id: str) -> dict:
    sup = read_sql("SELECT * FROM suppliers WHERE supplier_id = :s", {"s": supplier_id})
    if sup.empty:
        raise HTTPException(status_code=404, detail=f"supplier {supplier_id} not found")
    hist = read_sql("""
        SELECT month, on_time_rate, defect_rate, avg_lead_time_days, lead_time_std_days, fill_rate,
               capacity_utilisation, price_index, disruption_next_month
        FROM supplier_monthly WHERE supplier_id = :s ORDER BY month
    """, {"s": supplier_id})
    risk = read_sql("SELECT * FROM risk_scores WHERE entity_type='supplier' AND entity_id=:s", {"s": supplier_id})
    return {"supplier": sup.iloc[0].to_dict(), "history": hist.round(4).to_dict("records"),
            "risk": risk.iloc[0].to_dict() if not risk.empty else None}


@router.post("/api/v1/shipments/delay-prediction", response_model=DelayPrediction)
def predict_delay(payload: ShipmentFeatures) -> DelayPrediction:
    bundle = loader.delay_bundle()
    row = pd.DataFrame([{
        "shipping_mode": payload.shipping_mode, "category": payload.category,
        "department": payload.department, "market": payload.market, "region": payload.region,
        "customer_segment": payload.customer_segment, "quantity": payload.quantity,
        "unit_price": payload.unit_price, "discount_rate": payload.discount_rate,
        "days_scheduled": payload.days_scheduled, "item_count": payload.item_count,
        "order_date": payload.order_date,
    }])
    X = make_features(row, bundle["priors"])
    prob = float(bundle["model"].predict_proba(X)[:, 1][0])
    thr = float(bundle["operating_threshold"])
    expected = None
    try:
        reg = loader.delay_regressor()
        expected = round(float(reg["model"].predict(X[reg["features"]])[0]), 2)
    except Exception:
        expected = None
    band = "high" if prob >= thr else ("medium" if prob >= thr * 0.6 else "low")
    return DelayPrediction(delay_probability=round(prob, 4), predicted_late=prob >= thr,
                           operating_threshold=thr, expected_delivery_days=expected,
                           risk_band=band, model_version="shipment_delay-v1")


@router.get("/api/v1/shipments/recent")
def recent_shipments(limit: int = Query(25, ge=1, le=200), category: str | None = None) -> dict:
    from src.risk.scoring import shipment_risk_table

    ship = shipment_risk_table(days=120)
    if category:
        ship = ship[ship["category"] == category]
    top = ship.sort_values("delay_probability", ascending=False).head(limit)
    return {"count": int(len(ship)), "predicted_late": int(ship["predicted_late"].sum()),
            "shipments": top[["shipment_id", "category", "market", "shipping_mode", "delay_probability",
                              "predicted_late", "is_late"]].round(4).to_dict("records")}


@router.get("/api/v1/inventory/critical", response_model=list[InventoryRisk])
def inventory_critical(limit: int = Query(10, ge=1, le=100), min_probability: float = 0.0) -> list[InventoryRisk]:
    inv = loader.inventory_risk()
    inv = inv[inv["stockout_probability"] >= min_probability]
    if "coverage_below_lead_time" in inv:
        inv = inv.assign(_crit=(inv["stockout_probability"] >= 0.35) | (inv["coverage_below_lead_time"] == 1))
        inv = inv.sort_values(["_crit", "stockout_probability"], ascending=False)
    else:
        inv = inv.sort_values("stockout_probability", ascending=False)
    cols = ["product_card_id", "name", "category", "on_hand", "in_transit", "lead_time_days",
            "forecast_lead_time_demand", "stockout_probability", "coverage_weeks", "recommended_reorder_units"]
    return [InventoryRisk(**r) for r in inv.head(limit)[cols].round(4).to_dict("records")]


@router.get("/api/v1/inventory/forecast/{product_id}")
def inventory_forecast(product_id: int) -> dict:
    import json as _json

    path = settings.models_dir / "forecast_next12w.json"
    forecasts = _json.loads(path.read_text())
    if str(product_id) not in forecasts:
        raise HTTPException(status_code=404, detail="no forecast for this product (top-40 products only)")
    prod = read_sql("SELECT * FROM products WHERE product_card_id = :p", {"p": product_id})
    return {"product": prod.iloc[0].to_dict() if not prod.empty else None,
            "horizon_weeks": 12, "forecasts": forecasts[str(product_id)]}


@router.get("/api/v1/anomalies", response_model=list[AnomalyRecord])
def anomalies(limit: int = Query(25, ge=1, le=200)) -> list[AnomalyRecord]:
    df = read_sql("""
        SELECT entity_id, detected_on, score, method, reasons FROM anomalies
        ORDER BY score DESC LIMIT :limit
    """, {"limit": limit})
    import json as _json

    records = []
    for r in df.to_dict("records"):
        reasons = r.get("reasons")
        if isinstance(reasons, str):
            try:
                reasons = _json.loads(reasons)
            except Exception:
                reasons = []
        records.append({**r, "reasons": reasons or []})
    return [AnomalyRecord(**r) for r in records]
