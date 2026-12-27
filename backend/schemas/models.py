"""Pydantic request/response models for the API."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    database: str
    models_loaded: list[str]
    llm_provider: str


class ShipmentFeatures(BaseModel):
    shipping_mode: Literal["Standard Class", "Second Class", "First Class", "Same Day"]
    category: str
    department: str = "unknown"
    market: str
    region: str = "unknown"
    customer_segment: str = "Consumer"
    quantity: int = Field(gt=0, le=10_000)
    unit_price: float = Field(ge=0)
    discount_rate: float = Field(ge=0, le=1, default=0.0)
    days_scheduled: int = Field(gt=0, le=30)
    item_count: int = Field(gt=0, le=100, default=1)
    order_date: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("discount_rate")
    @classmethod
    def _rate_bounds(cls, v: float) -> float:
        return min(max(v, 0.0), 1.0)


class DelayPrediction(BaseModel):
    delay_probability: float
    predicted_late: bool
    operating_threshold: float
    expected_delivery_days: float | None = None
    risk_band: str
    model_version: str


class RiskComponents(BaseModel):
    supplier: float | None = None
    shipment: float | None = None
    inventory: float | None = None


class SupplierRisk(BaseModel):
    supplier_id: str
    name: str | None = None
    category: str | None = None
    combined_score: float
    risk_category: str
    supplier_component: float | None = None
    shipment_component: float | None = None
    inventory_component: float | None = None
    components: dict[str, Any] = Field(default_factory=dict)


class InventoryRisk(BaseModel):
    product_card_id: int
    name: str
    category: str
    on_hand: int
    in_transit: int
    lead_time_days: int
    forecast_lead_time_demand: float
    stockout_probability: float
    coverage_weeks: float
    recommended_reorder_units: int


class AnomalyRecord(BaseModel):
    entity_id: str
    detected_on: date
    score: float
    method: str
    reasons: list[dict[str, Any]]


class RecommendationRequest(BaseModel):
    product_card_id: int
    demand: int | None = Field(default=None, gt=0)
    scenario: Literal["lowest_cost", "lowest_risk", "fastest_delivery", "balanced"] | None = None


class AssistantRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=5, ge=1, le=10)
