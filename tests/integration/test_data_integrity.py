"""Database integrity: what the platform claims to have, it has."""
from __future__ import annotations

import pytest

from src.data.db import read_sql, table_counts


@pytest.fixture(scope="module")
def counts():
    return table_counts()


def test_core_tables_are_populated(counts):
    for table, minimum in {"shipments": 100000, "orders": 10000, "products": 100,
                           "demand_history": 10000, "suppliers": 50, "supplier_monthly": 2000,
                           "inventory_snapshots": 2000}.items():
        assert counts.get(table, 0) >= minimum, f"{table} has {counts.get(table, 0)} rows"


def test_risk_layer_is_built(counts):
    assert counts.get("risk_scores", 0) > 0
    assert counts.get("alerts", 0) > 0
    assert counts.get("anomalies", 0) > 0


def test_shipment_keys_are_unique_and_complete():
    row = read_sql("""
        SELECT COUNT(*) n, COUNT(DISTINCT shipment_id) d, SUM(CASE WHEN order_id IS NULL THEN 1 ELSE 0 END) nulls
        FROM shipments
    """).iloc[0]
    assert row["n"] == row["d"]
    assert row["nulls"] == 0


def test_real_and_synthetic_sources_are_labelled():
    ship = read_sql("SELECT SUM(is_synthetic) s FROM shipments").iloc[0]["s"]
    sup = read_sql("SELECT AVG(is_synthetic) s FROM suppliers").iloc[0]["s"]
    inv = read_sql("SELECT AVG(is_synthetic) s FROM inventory_snapshots").iloc[0]["s"]
    assert ship == 0
    assert sup == 1
    assert inv == 1


def test_order_dates_within_expected_range():
    row = read_sql("SELECT MIN(order_date) a, MAX(order_date) b FROM shipments").iloc[0]
    assert str(row["a"]).startswith("2015")
    assert str(row["b"]).startswith("2018")


def test_risk_scores_reference_existing_entities():
    missing = read_sql("""
        SELECT COUNT(*) n FROM risk_scores r
        LEFT JOIN suppliers s ON s.supplier_id = r.entity_id AND r.entity_type = 'supplier'
        WHERE r.entity_type = 'supplier' AND s.supplier_id IS NULL
    """).iloc[0]["n"]
    assert missing == 0
