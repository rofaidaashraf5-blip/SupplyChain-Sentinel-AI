"""Phase 2 - clean the raw DataCo export into analysis-ready tables.

Outputs (data/processed/):
  shipments.parquet   one row per order line item (the modelling grain)
  orders.parquet      one row per order
  products.parquet    product dimension
  demand_daily.parquet product x day demand series (real)
  prepare_report.json computed data-quality facts used by the docs

PII columns (customer name, email, password, street) are never read.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("prepare")

USECOLS = [
    "Type", "Days for shipping (real)", "Days for shipment (scheduled)",
    "Delivery Status", "Late_delivery_risk", "Category Name", "Customer Segment",
    "Department Name", "Market", "Order Country", "Order Id", "Order Item Discount Rate",
    "Order Item Id", "Order Item Product Price", "Order Item Profit Ratio",
    "Order Item Quantity", "Order Profit Per Order", "Order Region", "Order State",
    "Order Status", "Product Card Id", "Product Name", "Product Price",
    "Sales", "Shipping Mode", "order date (DateOrders)", "shipping date (DateOrders)",
]
DTYPES = {
    "Type": "category", "Delivery Status": "category", "Category Name": "category",
    "Customer Segment": "category", "Department Name": "category", "Market": "category",
    "Order Country": "category", "Order Region": "category", "Order State": "category",
    "Order Status": "category", "Shipping Mode": "category", "Product Name": "category",
    "Order Id": "int64", "Order Item Id": "int64", "Product Card Id": "int64",
    "Late_delivery_risk": "int8", "Days for shipping (real)": "int16",
    "Days for shipment (scheduled)": "int16", "Order Item Quantity": "int32",
}


def load_raw() -> pd.DataFrame:
    raw = settings.data_raw / "DataCoSupplyChainDataset.csv"
    if not raw.exists():
        raise SystemExit("Raw dataset missing. Run scripts/01_download_data.py")
    df = pd.read_csv(raw, usecols=USECOLS, dtype=DTYPES, encoding="latin-1", low_memory=False)
    df["order_date"] = pd.to_datetime(df["order date (DateOrders)"], format="mixed", errors="coerce")
    df["shipping_date"] = pd.to_datetime(df["shipping date (DateOrders)"], format="mixed", errors="coerce")
    return df


def build_shipments(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "shipment_id": df["Order Item Id"].astype("int64"),
        "order_id": df["Order Id"].astype("int64"),
        "product_card_id": df["Product Card Id"].astype("int64"),
        "order_date": df["order_date"],
        "shipping_date": df["shipping_date"],
        "days_scheduled": df["Days for shipment (scheduled)"].astype("int16"),
        "days_real": df["Days for shipping (real)"].astype("int16"),
        "delivery_status": df["Delivery Status"].astype(str),
        "is_late": df["Late_delivery_risk"].astype("int8"),
        "shipping_mode": df["Shipping Mode"].astype(str),
        "quantity": df["Order Item Quantity"].astype("int32"),
        "unit_price": df["Order Item Product Price"].astype("float32"),
        "sales": df["Sales"].astype("float32"),
        "profit": df["Order Profit Per Order"].astype("float32"),
        "discount_rate": df["Order Item Discount Rate"].astype("float32"),
        "profit_ratio": df["Order Item Profit Ratio"].astype("float32"),
        "market": df["Market"].astype(str),
        "region": df["Order Region"].astype(str),
        "country": df["Order Country"].astype(str),
        "department": df["Department Name"].astype(str),
        "category": df["Category Name"].astype(str),
        "customer_segment": df["Customer Segment"].astype(str),
        "order_status": df["Order Status"].astype(str),
        "payment_type": df["Type"].astype(str),
    })
    out["delay_days"] = (out["days_real"] - out["days_scheduled"]).astype("int16")
    out["order_date"] = pd.to_datetime(out["order_date"])
    out["shipping_date"] = pd.to_datetime(out["shipping_date"])
    # duplicate shipment ids would break the primary key - keep the first
    dupes = int(out["shipment_id"].duplicated().sum())
    out = out.drop_duplicates("shipment_id", keep="first").reset_index(drop=True)
    log.info("shipments: %s rows (%s duplicate ids dropped)", len(out), dupes)
    out.attrs["duplicate_shipment_ids"] = dupes
    return out


def build_products(shipments: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    prod = (
        raw.groupby("Product Card Id")
        .agg(
            name=("Product Name", lambda s: str(s.iloc[0])),
            category=("Category Name", lambda s: str(s.iloc[0])),
            department=("Department Name", lambda s: str(s.iloc[0])),
            unit_price=("Product Price", "median"),
        )
        .reset_index()
        .rename(columns={"Product Card Id": "product_card_id"})
    )
    prod["unit_price"] = prod["unit_price"].round(2)
    return prod


def build_orders(shipments: pd.DataFrame) -> pd.DataFrame:
    orders = (
        shipments.groupby("order_id")
        .agg(
            order_date=("order_date", "min"),
            market=("market", "first"),
            region=("region", "first"),
            country=("country", "first"),
            customer_segment=("customer_segment", "first"),
            order_status=("order_status", "first"),
            shipping_mode=("shipping_mode", "first"),
            item_count=("shipment_id", "count"),
            total_sales=("sales", "sum"),
            total_profit=("profit", "sum"),
        )
        .reset_index()
    )
    return orders


def build_demand(shipments: pd.DataFrame) -> pd.DataFrame:
    demand = shipments.copy()
    demand["demand_date"] = demand["order_date"].dt.normalize()
    agg = (
        demand.groupby(["product_card_id", "demand_date"])
        .agg(units=("quantity", "sum"), revenue=("sales", "sum"))
        .reset_index()
    )
    agg["units"] = agg["units"].astype("int32")
    agg["revenue"] = agg["revenue"].round(2).astype("float32")
    return agg.sort_values(["product_card_id", "demand_date"]).reset_index(drop=True)


def main() -> dict:
    settings.ensure_dirs()
    raw = load_raw()
    shipments = build_shipments(raw)
    products = build_products(shipments, raw)
    orders = build_orders(shipments)
    demand = build_demand(shipments)

    shipments.drop(columns=["profit_ratio"], errors="ignore").to_parquet(settings.data_processed / "shipments.parquet", index=False)
    products.to_parquet(settings.data_processed / "products.parquet", index=False)
    orders.to_parquet(settings.data_processed / "orders.parquet", index=False)
    demand.to_parquet(settings.data_processed / "demand_daily.parquet", index=False)

    report = {
        "shipments": int(len(shipments)),
        "orders": int(len(orders)),
        "products": int(len(products)),
        "demand_rows": int(len(demand)),
        "date_range": [str(shipments["order_date"].min().date()), str(shipments["order_date"].max().date())],
        "late_share": round(float(shipments["is_late"].mean()), 4),
        "duplicate_shipment_ids_dropped": int(shipments.attrs.get("duplicate_shipment_ids", 0)),
        "missing_after_cleaning": {c: int(v) for c, v in shipments.isna().sum().items() if v > 0},
        "order_status_counts": shipments["order_status"].value_counts().to_dict(),
        "late_rate_by_shipping_mode": {
            k: round(float(v), 4) for k, v in shipments.groupby("shipping_mode")["is_late"].mean().items()
        },
        "late_rate_by_category": {
            k: round(float(v), 4)
            for k, v in shipments.groupby("category")["is_late"].mean().sort_values(ascending=False).items()
        },
        "delay_days_distribution": {
            str(k): int(v) for k, v in shipments["delay_days"].value_counts().sort_index().items()
        },
        "cancelled_or_fraud_rows": int(
            shipments["order_status"].isin(["CANCELED", "SUSPECTED_FRAUD"]).sum()
        ),
        "negative_profit_share": round(float((shipments["profit"] < 0).mean()), 4),
        "products_per_category": products["category"].value_counts().to_dict(),
        "demand_days_per_product_median": float(demand.groupby("product_card_id").size().median()),
    }
    (settings.data_processed / "prepare_report.json").write_text(json.dumps(report, indent=2))
    log.info("processed tables written: %s shipments, %s products", len(shipments), len(products))
    print(json.dumps({k: report[k] for k in ("shipments", "orders", "products", "demand_rows", "late_share", "date_range")}, indent=2))
    return report


if __name__ == "__main__":
    main()
