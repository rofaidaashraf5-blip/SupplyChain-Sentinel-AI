# Project Requirements

Derived from the specification, with the implementation status of each requirement.

## Product

An enterprise-oriented AI platform that predicts supply chain disruptions, assesses supplier risk,
forecasts shipment delays and demand, monitors inventory risk, detects anomalies and recommends decisions.
Functional software product - not a notebook or a static dashboard.

Status: implemented. API + dashboard + trained models + tests + Docker.

## Functional requirements

| # | Requirement | Status | Where |
|---|---|---|---|
| F1 | Supplier disruption risk model with risk scores, categories and explanations | Done | `src/models/train_supplier_risk.py` |
| F2 | Compare Logistic Regression, Random Forest, XGBoost, Gradient Boosting | Done | same |
| F3 | SHAP explainability | Done | TreeSHAP via `pred_contribs` |
| F4 | Shipment delay classification + expected delivery time regression | Done | `src/models/train_shipment_delay.py` |
| F5 | No data leakage; features known at prediction time | Done | `src/features/shipment_features.py`, tests |
| F6 | Demand forecasting with naive, moving average, exponential smoothing, ARIMA, ML | Done | `src/models/train_demand_forecast.py` |
| F7 | MAE / RMSE / WAPE with chronological validation | Done | same |
| F8 | Stockout risk, coverage, reorder recommendation | Done | same |
| F9 | Anomaly detection with Isolation Forest, LOF, statistical rules, explanations | Done | `src/models/train_anomaly.py` |
| F10 | Anomalies never labelled fraud | Done | dashboard copy, docs, DB |
| F11 | Alternative supplier recommendation with multi-criteria scoring | Done | `src/optimization/recommender.py` |
| F12 | Mathematical optimisation with capacity and product constraints (OR-Tools) | Done | same |
| F13 | Scenario comparison: cost, risk, speed, balanced | Done | same |
| F14 | Natural-language assistant grounded in the database | Done | `src/rag/assistant.py` |
| F15 | RAG over records and reports | Done | `src/rag/retriever.py`, `documents.py` |
| F16 | Configurable LLM provider interface | Done | `src/rag/llm.py` (none/openai/anthropic/ollama) |
| F17 | Assistant must not fabricate numbers | Done | fact-first composition + numeric guard |
| F18 | Unified risk scoring layer with configurable weights and alerts | Done | `src/risk/scoring.py` |
| F19 | Distinguish model probabilities, heuristic scores and business thresholds | Done | component metadata in `risk_scores.components` |
| F20 | Eight-page professional dashboard, all metrics computed | Done | `frontend/` |
| F21 | Modular FastAPI backend with validation, schemas, error handling, logging | Done | `backend/` |
| F22 | Unit, API, data-validation, model-inference and integration tests | Done | `tests/` (50 passing) |
| F23 | Runs from a clean environment without LLM credentials | Done | default provider `none` |
| F24 | Docker + Docker Compose with PostgreSQL | Done | `Dockerfile`, `docker-compose.yml` |
| F25 | Professional documentation set | Done | README + `docs/` |

## Non-functional requirements

- Reproducibility: fixed `RANDOM_SEED`, saved artifacts, report JSON written by the training scripts.
- No hardcoded KPI values: dashboard and API read from the database and reports.
- No secrets in the repository: `.env.example` only, environment variables at runtime.
- Portability: PostgreSQL in production, SQLite for local development, no Postgres-only types.

## Explicitly out of scope

- Automatic purchase-order execution (the platform recommends, humans commit).
- Live ERP integration (no company system available); the schema is ready for one.
- Fraud determination from anomaly flags.
