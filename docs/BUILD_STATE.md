# Build state (working notes)

Internal progress tracker for the incremental build. Updated at each phase boundary.

## Done and verified by running

| Area | Status | Evidence |
|---|---|---|
| Dataset acquisition + audit | done | `docs/DATA_AUDIT.md`, `docs/data_audit.json` (180,519 rows, 53 cols, 2015-01-01..2018-01-31) |
| Cleaning + processed tables | done | `data/processed/*.parquet`, `data/processed/prepare_report.json` |
| Relational schema + load | done | 11 tables, row counts printed by `src/data/load_db.py` |
| Synthetic suppliers / panel / inventory (labelled) | done | `data/synthetic/*.csv`, `data/synthetic/synthetic_meta.json` |
| Module 2 shipment delay (real) | done | `models/reports/shipment_delay.json`, 4 classifiers + 4 regressors, TreeSHAP |
| Module 1 supplier risk (synthetic panel) | done | `models/reports/supplier_risk.json`, 4 classifiers, TreeSHAP + coefficients |
| Module 3 demand forecast + inventory risk (real demand) | done | `models/reports/demand_forecast.json`, 6 models, MAE/RMSE/WAPE, stockout risk |
| Module 4 anomaly detection (real shipments) | done | `models/reports/anomaly_detection.json`, IForest/LOF/robust z, injected-scenario precision@K |

## Remaining (next runs)

1. Anomaly: change the "share flagged" KPI to a >=2-deviating-features rule (currently a max-z rule flags 78% of records on at least one heavy-tailed feature).
2. Risk scoring engine (`src/risk/`): calibrated component combination, categories, alert generation, risk history written to `risk_scores` + `alerts`.
3. Module 5: supplier recommendation + OR-Tools allocation (4 scenarios), `allocation_plans`.
4. Module 6: RAG (TF-IDF index over DB-derived documents) + LLM provider interface with a deterministic grounded fallback; intent routing.
5. FastAPI backend (`backend/`): routers for all modules, Pydantic schemas, error handling, logging.
6. Streamlit dashboard (`frontend/`): 8 pages, navy/slate design, all metrics from computed artifacts/DB.
7. Tests (`tests/`): unit, API, data validation, model inference, integration; pytest.
8. `requirements.txt`, `.env.example`, `Dockerfile`, `docker-compose.yml`, `scripts/` (download, build db, train all, run).
9. README + `docs/PROJECT_REQUIREMENTS.md`, `SYSTEM_ARCHITECTURE.md`, `DATA_DICTIONARY.md`, `MODEL_EVALUATION.md`, `USER_GUIDE.md`.
10. GitHub publish to `rofaidaashraf5-blip` (needs a fresh token; the Dec 2026 classic token expired).

## Data decisions that must stay visible

- DataCo has no supplier id, inventory, purchase cost or supplier lead time -> supplier and inventory layers are synthetic and labelled.
- DataCo demand collapses after 2017-09 (2.1k units/month vs ~11k before) -> forecasting and the inventory simulation end at 2017-09-30.
- Late delivery is dominated by shipping mode -> every shipment model is reported next to the shipping-mode-only baseline.

## Status at the end of the build run (27 Dec 2026, 22:10 EET)

Done: modules 1-6, risk engine, API, 8-page dashboard, 46 passing tests, Docker, requirements,
.env.example, scripts, Makefile, README and the five docs (MODEL_EVALUATION.md is generated from
models/reports/*.json). Charts verified visually by rendering the dashboard figures to PNG.

BLOCKED - GitHub publish. The agent shell is not allowed to add or change git remotes
("The workspace git remote is managed by setup"), and the connected GitHub integration exposes only
read actions (get-repo, search-code, list-issues, create-issue, list/create PR) - no repo creation and
no file upload. So the repository is committed locally on branch `main` (2 commits, 117 files) but
cannot be pushed from this environment. Needs either a provisioned/managed remote for this repo or a
sanctioned push path; the vault token is in place and unused.

## Remaining polish

- Capture real dashboard screenshots into docs/screenshots/ (README references them).
- Optional: wire the dashboard to the API via API_URL instead of importing services directly.
