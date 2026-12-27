"""Unified relational model for SupplyChain Sentinel AI.

Portable between PostgreSQL (production) and SQLite (local dev): no
Postgres-only types, JSON columns via SQLAlchemy's generic JSON type.

Provenance is explicit on every table that mixes sources: `is_synthetic`
marks records that were simulated because the public dataset does not carry
them (suppliers, inventory). Nothing simulated is ever presented as real
company performance.
"""
from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Supplier(Base):
    __tablename__ = "suppliers"

    supplier_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    country: Mapped[str] = mapped_column(String(60))
    region: Mapped[str] = mapped_column(String(60))
    category: Mapped[str] = mapped_column(String(60), index=True)
    tier: Mapped[int] = mapped_column(Integer, default=2)
    capacity_units_month: Mapped[int] = mapped_column(Integer)
    unit_cost_index: Mapped[float] = mapped_column(Float)          # 1.0 = market average
    lead_time_days_promised: Mapped[float] = mapped_column(Float)
    quality_certifications: Mapped[str] = mapped_column(String(200), default="")
    years_active: Mapped[float] = mapped_column(Float, default=5.0)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)

    monthly: Mapped[list["SupplierMonthly"]] = relationship(back_populates="supplier")


class SupplierMonthly(Base):
    """Supplier-month performance panel: the training grain for Module 1.

    Features of month t predict `disruption_next_month`.
    """

    __tablename__ = "supplier_monthly"
    __table_args__ = (UniqueConstraint("supplier_id", "month", name="uq_supplier_month"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"), index=True)
    month: Mapped[date] = mapped_column(Date, index=True)
    orders_received: Mapped[int] = mapped_column(Integer)
    on_time_rate: Mapped[float] = mapped_column(Float)
    defect_rate: Mapped[float] = mapped_column(Float)
    avg_lead_time_days: Mapped[float] = mapped_column(Float)
    lead_time_std_days: Mapped[float] = mapped_column(Float)
    price_index: Mapped[float] = mapped_column(Float)             # vs contract baseline
    fill_rate: Mapped[float] = mapped_column(Float)
    capacity_utilisation: Mapped[float] = mapped_column(Float)
    disruption_events: Mapped[int] = mapped_column(Integer, default=0)
    disruption_next_month: Mapped[int] = mapped_column(Integer, index=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)

    supplier: Mapped[Supplier] = relationship(back_populates="monthly")


class Product(Base):
    __tablename__ = "products"

    product_card_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(80), index=True)
    department: Mapped[str] = mapped_column(String(80))
    unit_price: Mapped[float] = mapped_column(Float)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    market: Mapped[str] = mapped_column(String(60))
    region: Mapped[str] = mapped_column(String(80))
    country: Mapped[str] = mapped_column(String(80))
    customer_segment: Mapped[str] = mapped_column(String(40))
    order_status: Mapped[str] = mapped_column(String(40))
    shipping_mode: Mapped[str] = mapped_column(String(40))
    item_count: Mapped[int] = mapped_column(Integer)
    total_sales: Mapped[float] = mapped_column(Float)
    total_profit: Mapped[float] = mapped_column(Float)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class Shipment(Base):
    """One order line item = one shipment record (DataCo grain)."""

    __tablename__ = "shipments"

    shipment_id: Mapped[int] = mapped_column(Integer, primary_key=True)  # Order Item Id
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.order_id"), index=True)
    product_card_id: Mapped[int] = mapped_column(ForeignKey("products.product_card_id"), index=True)
    order_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    shipping_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    days_scheduled: Mapped[int] = mapped_column(Integer)
    days_real: Mapped[int] = mapped_column(Integer)
    delay_days: Mapped[int] = mapped_column(Integer)
    is_late: Mapped[int] = mapped_column(Integer, index=True)
    delivery_status: Mapped[str] = mapped_column(String(40))
    shipping_mode: Mapped[str] = mapped_column(String(40), index=True)
    quantity: Mapped[int] = mapped_column(Integer)
    unit_price: Mapped[float] = mapped_column(Float)
    sales: Mapped[float] = mapped_column(Float)
    profit: Mapped[float] = mapped_column(Float)
    discount_rate: Mapped[float] = mapped_column(Float)
    market: Mapped[str] = mapped_column(String(60), index=True)
    region: Mapped[str] = mapped_column(String(80))
    department: Mapped[str] = mapped_column(String(80))
    category: Mapped[str] = mapped_column(String(80), index=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class DemandHistory(Base):
    __tablename__ = "demand_history"
    __table_args__ = (UniqueConstraint("product_card_id", "demand_date", name="uq_demand_product_day"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_card_id: Mapped[int] = mapped_column(ForeignKey("products.product_card_id"), index=True)
    demand_date: Mapped[date] = mapped_column(Date, index=True)
    units: Mapped[int] = mapped_column(Integer)
    revenue: Mapped[float] = mapped_column(Float)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class InventorySnapshot(Base):
    """Weekly inventory state. Simulated on top of real demand (labelled)."""

    __tablename__ = "inventory_snapshots"
    __table_args__ = (UniqueConstraint("product_card_id", "snapshot_date", name="uq_inventory_product_week"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_card_id: Mapped[int] = mapped_column(ForeignKey("products.product_card_id"), index=True)
    snapshot_date: Mapped[date] = mapped_column(Date, index=True)
    on_hand: Mapped[int] = mapped_column(Integer)
    in_transit: Mapped[int] = mapped_column(Integer)
    reorder_point: Mapped[int] = mapped_column(Integer)
    safety_stock: Mapped[int] = mapped_column(Integer)
    lead_time_days: Mapped[int] = mapped_column(Integer)
    unit_cost: Mapped[float] = mapped_column(Float)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)


class RiskScore(Base):
    __tablename__ = "risk_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(20), index=True)   # supplier|shipment|product
    entity_id: Mapped[str] = mapped_column(String(40), index=True)
    score_date: Mapped[date] = mapped_column(Date, index=True)
    # nullable: a component is NULL when the entity's category has no records for it,
    # and the combined index re-normalises over the components that exist
    supplier_component: Mapped[float | None] = mapped_column(Float, nullable=True)
    shipment_component: Mapped[float | None] = mapped_column(Float, nullable=True)
    inventory_component: Mapped[float | None] = mapped_column(Float, nullable=True)
    combined_score: Mapped[float] = mapped_column(Float, index=True)
    risk_category: Mapped[str] = mapped_column(String(20), index=True)
    components: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str] = mapped_column(String(40), default="risk-v1")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_type: Mapped[str] = mapped_column(String(40), index=True)
    severity: Mapped[str] = mapped_column(String(20), index=True)
    entity_type: Mapped[str] = mapped_column(String(20))
    entity_id: Mapped[str] = mapped_column(String(40))
    message: Mapped[str] = mapped_column(Text)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Anomaly(Base):
    __tablename__ = "anomalies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(30), index=True)
    entity_id: Mapped[str] = mapped_column(String(40), index=True)
    detected_on: Mapped[date] = mapped_column(Date, index=True)
    method: Mapped[str] = mapped_column(String(40))
    score: Mapped[float] = mapped_column(Float)
    is_anomaly: Mapped[int] = mapped_column(Integer)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    features: Mapped[dict] = mapped_column(JSON, default=dict)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(80), index=True)
    task: Mapped[str] = mapped_column(String(40))
    version: Mapped[str] = mapped_column(String(40))
    trained_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact_path: Mapped[str] = mapped_column(String(300))
    training_rows: Mapped[int] = mapped_column(Integer, default=0)
    training_is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    notes: Mapped[str] = mapped_column(Text, default="")


class AllocationPlan(Base):
    __tablename__ = "allocation_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scenario: Mapped[str] = mapped_column(String(40), index=True)   # balanced|cost|risk|speed
    product_card_id: Mapped[int] = mapped_column(Integer, index=True)
    period: Mapped[str] = mapped_column(String(20))
    solver: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20))
    total_units: Mapped[int] = mapped_column(Integer)
    total_cost: Mapped[float] = mapped_column(Float)
    expected_risk: Mapped[float] = mapped_column(Float)
    expected_lead_time: Mapped[float] = mapped_column(Float)
    allocations: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
