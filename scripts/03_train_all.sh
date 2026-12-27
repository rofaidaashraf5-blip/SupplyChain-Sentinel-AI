#!/usr/bin/env bash
# Train every model. Staged so each step fits in a small container.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.models.train_shipment_delay cls logistic_regression,random_forest
python -m src.models.train_shipment_delay cls gradient_boosting,xgboost
python -m src.models.train_shipment_delay reg linear_regression,xgboost,gradient_boosting
python -m src.models.train_shipment_delay reg random_forest
python -m src.models.train_shipment_delay finalize
python -m src.models.train_supplier_risk
python -m src.models.train_demand_forecast
python -m src.models.train_anomaly
