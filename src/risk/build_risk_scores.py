"""Compute and persist the unified risk layer (risk_scores + alerts tables)."""
from __future__ import annotations

from datetime import date

from src.data.db import session_scope
from src.data.schema import Alert, RiskScore
from src.risk.scoring import build_alerts, build_entity_scores
from src.utils.logging import get_logger

log = get_logger("risk-build")


def main() -> dict:
    suppliers, products, shipments = build_entity_scores()
    alerts = build_alerts(suppliers, products, shipments)
    today = date.today()

    with session_scope() as s:
        s.query(RiskScore).delete()
        s.query(Alert).delete()
        for df in (suppliers, products):
            for r in df.itertuples(index=False):
                s.add(RiskScore(entity_type=r.entity_type, entity_id=r.entity_id, score_date=today,
                                supplier_component=r.supplier_component,
                                shipment_component=r.shipment_component,
                                inventory_component=r.inventory_component,
                                combined_score=r.combined_score, risk_category=r.risk_category,
                                components=r.components, model_version="risk-v1"))
        for a in alerts:
            s.add(Alert(alert_type=a["alert_type"], severity=a["severity"], entity_type=a["entity_type"],
                        entity_id=a["entity_id"], message=a["message"], details=a["details"]))

    summary = {
        "suppliers_scored": int(len(suppliers)),
        "products_scored": int(len(products)),
        "suppliers_by_category": suppliers["risk_category"].value_counts().to_dict() if not suppliers.empty else {},
        "products_by_category": products["risk_category"].value_counts().to_dict() if not products.empty else {},
        "alerts": len(alerts),
        "top_suppliers": suppliers.sort_values("combined_score", ascending=False).head(5)[
            ["entity_id", "combined_score", "risk_category"]].to_dict("records") if not suppliers.empty else [],
    }
    print(summary)
    return summary


if __name__ == "__main__":
    main()
