"""Shared pytest fixtures. Kept small so the suite runs in seconds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def shipment_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    modes = ["Standard Class", "Second Class", "First Class", "Same Day"]
    return pd.DataFrame({
        "shipment_id": np.arange(n),
        "order_id": np.arange(n),
        "product_card_id": rng.integers(1, 50, n),
        "order_date": pd.date_range("2017-01-01", periods=n, freq="D"),
        "days_scheduled": rng.integers(0, 5, n),
        "days_real": rng.integers(0, 5, n),
        "is_late": rng.integers(0, 2, n),
        "shipping_mode": rng.choice(modes, n),
        "quantity": rng.integers(1, 10, n),
        "unit_price": rng.uniform(10, 500, n).round(2),
        "discount_rate": rng.uniform(0, 0.3, n).round(3),
        "market": rng.choice(["Europe", "Pacific Asia", "LATAM"], n),
        "region": rng.choice(["Western Europe", "Eastern Asia", "Caribbean"], n),
        "department": rng.choice(["Fitness", "Apparel"], n),
        "category": rng.choice(["Cleats", "Cardio Equipment", "Women's Apparel"], n),
        "customer_segment": rng.choice(["Consumer", "Corporate"], n),
        "item_count": rng.integers(1, 5, n),
        "order_status": rng.choice(["COMPLETE", "PENDING", "CANCELED"], n),
    })


@pytest.fixture(scope="session")
def priors() -> dict:
    return {"global": 0.55, "market": {"Europe": 0.6, "Pacific Asia": 0.5, "LATAM": 0.4},
            "category": {"Cleats": 0.5, "Cardio Equipment": 0.6, "Women's Apparel": 0.45},
            "mode": {"Standard Class": 0.38, "Second Class": 0.77, "First Class": 0.95, "Same Day": 0.46}}


@pytest.fixture(scope="session")
def supplier_candidates() -> pd.DataFrame:
    return pd.DataFrame({
        "supplier_id": [f"SUP-{i:03d}" for i in range(1, 7)],
        "name": [f"Supplier {i}" for i in range(1, 7)],
        "country": ["China", "India", "Turkey", "Italy", "Egypt", "Brazil"],
        "capacity": [1500, 2500, 1200, 3000, 800, 2000],
        "cost_index": [0.9, 1.05, 1.2, 1.1, 0.85, 0.95],
        "lead_time": [21, 14, 28, 18, 10, 30],
        "defect_rate": [0.01, 0.03, 0.02, 0.05, 0.09, 0.04],
        "risk": [0.2, 0.35, 0.55, 0.15, 0.45, 0.25],
        "reliability": [0.8, 0.65, 0.45, 0.85, 0.55, 0.75],
    })
