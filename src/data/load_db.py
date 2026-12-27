"""Load the processed + synthetic tables into the relational database.

Idempotent: drops and recreates the schema, then bulk loads. Works against
PostgreSQL (DATABASE_URL=postgresql+psycopg2://...) or the SQLite fallback.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from src.data.db import get_engine, init_db, table_counts
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("load_db")


def _load(df: pd.DataFrame, table: str, engine) -> int:
    df.to_sql(table, engine, if_exists="append", index=False, chunksize=2000)
    log.info("loaded %-20s %7d rows", table, len(df))
    return len(df)


def main(drop: bool = True) -> dict:
    settings.ensure_dirs()
    engine = init_db(drop=drop)
    p = settings.data_processed
    s = settings.data_synthetic

    products = pd.read_parquet(p / "products.parquet")
    products["is_synthetic"] = False
    _load(products, "products", engine)

    orders = pd.read_parquet(p / "orders.parquet")
    orders["is_synthetic"] = False
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    _load(orders, "orders", engine)

    ship = pd.read_parquet(p / "shipments.parquet")
    keep = ["shipment_id", "order_id", "product_card_id", "order_date", "shipping_date",
            "days_scheduled", "days_real", "delay_days", "is_late", "delivery_status",
            "shipping_mode", "quantity", "unit_price", "sales", "profit", "discount_rate",
            "market", "region", "department", "category"]
    ship = ship[keep].copy()
    ship["order_date"] = pd.to_datetime(ship["order_date"])
    ship["shipping_date"] = pd.to_datetime(ship["shipping_date"])
    ship["is_synthetic"] = False
    _load(ship, "shipments", engine)

    demand = pd.read_parquet(p / "demand_daily.parquet")
    demand["is_synthetic"] = False
    _load(demand, "demand_history", engine)

    suppliers = pd.read_csv(s / "suppliers.csv")
    suppliers["quality_certifications"] = suppliers["quality_certifications"].fillna("")
    _load(suppliers, "suppliers", engine)

    panel = pd.read_csv(s / "supplier_monthly.csv", parse_dates=["month"])
    panel["month"] = panel["month"].dt.date
    _load(panel, "supplier_monthly", engine)

    inv = pd.read_csv(s / "inventory_snapshots.csv", parse_dates=["snapshot_date"])
    inv["snapshot_date"] = inv["snapshot_date"].dt.date
    _load(inv, "inventory_snapshots", engine)

    counts = table_counts(engine)
    log.info("row counts: %s", counts)
    with engine.connect() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_ship_order_date ON shipments(order_date)"))
        conn.commit()
    print(counts)
    return counts


if __name__ == "__main__":
    main()
