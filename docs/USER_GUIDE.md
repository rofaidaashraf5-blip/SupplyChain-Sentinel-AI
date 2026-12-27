# User Guide

## Who this is for

Supply chain, procurement, inventory and operations managers, and business analysts.

## Running the platform

```bash
make install          # dependencies
make data             # download + clean + synthetic layer + load database
make train            # train models, build risk scores, RAG index, docs
make serve            # API on :8000 (docs at /docs)
make dashboard        # dashboard on :8501
```

## A typical working session

1. **Executive Overview** - start here. Shipments monitored, late rate, suppliers at high or critical
   risk, open alerts, and the 12-month performance trend. Anything alarming has an entry in the alert table.
2. **Supplier Intelligence** - sort by risk index, open a supplier, and read its six-month history. The
   component chart shows whether the score came from supplier performance, shipment exposure or inventory.
   Expand "Why this score" for the exact weights and thresholds used.
3. **Shipment Monitoring** - filter by mode, category and market. The table shows delay probability per
   shipment; the platform flags the riskiest 20% because that is the review capacity the operating point
   assumes. Compare "predicted late" with "actually late" to see how the model is doing on this slice.
4. **Inventory Intelligence** - pick a product to see its 12-week forecast by model. The critical table
   gives stockout probability, weeks of cover and a reorder quantity.
5. **Anomaly Monitoring** - work the review list. Each flag lists the features that deviated and by how
   many robust standard deviations. Confirm or dismiss; nothing here is labelled fraud.
6. **Decision & Optimization** - choose a product and an order quantity. Compare four scenarios: lowest
   cost, lowest risk, fastest delivery, balanced. The trade-off chart shows what each choice buys and
   costs; the allocation table shows exactly how many units go to which supplier.
7. **AI Supply Chain Assistant** - ask in plain language. Every answer lists the records it used and the
   facts it computed. If no LLM key is configured the answer is a deterministic template over those facts.
8. **Model Performance** - the numbers behind every page: metrics per model, confusion matrix, feature
   importance, calibration, forecast errors, anomaly detector comparison, and the limitations.

## Reading the numbers responsibly

- The **risk index** is a weighted blend of model outputs with business weights. It ranks and prioritises;
  it is not a probability.
- **Delay probability** is a calibrated model output for a shipment, not a guarantee.
- **Supplier and inventory data are synthetic.** Treat supplier-level findings as a demonstration of the
  method; the pipelines accept real data unchanged.
- **Anomaly flags are for review**, not conclusions.

## Screenshots

`docs/screenshots/` holds a PNG of every page, captured from the running dashboard. Regenerate them by
starting the dashboard on port 8599 and running the capture script (`node shot.js` in the repository
root, which uses the local Chrome through puppeteer-core).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError` on a `.joblib` | models not trained | `bash scripts/03_train_all.sh` |
| Empty dashboard tables | database not built | `bash scripts/02_build_database.sh` |
| Assistant says "No supplier risk scores are available" | risk layer not built | `python -m src.risk.build_risk_scores` |
| `no such table` | `DATABASE_URL` points elsewhere | check `.env`; SQLite path resolves against the project root |
| Allocation `infeasible` | demand exceeds eligible capacity | the response reports `capacity_gap`; add suppliers or lower demand |

## Deploying the dashboard to Streamlit Community Cloud

The repository is self-sufficient: the SQLite database ships gzipped (`data/supplychain.db.gz`), the
model artifacts and reports are committed, and `frontend/bootstrap.py` expands the database and rebuilds
the retrieval index on first start. No shell step is needed.

Settings to use when creating the app:

| Field | Value |
|---|---|
| Repository | `rofaidaashraf5-blip/SupplyChain-Sentinel-AI` |
| Branch | `main` |
| Main file path | `frontend/app.py` |
| Python version | 3.11 (pinned in `runtime.txt`) |
| Secrets | none required |

Optional secrets, only if you want the LLM-polished assistant instead of the deterministic template:

```toml
LLM_PROVIDER = "openai"
LLM_MODEL = "gpt-4o-mini"
OPENAI_API_KEY = "sk-..."
```

Notes:

- First start takes a few seconds longer while the database is expanded from the archive.
- The community runtime is ephemeral: anything the app writes (for example refreshed caches) is lost on
  restart, and the app simply rebuilds what it needs.
- The FastAPI service is not part of this deployment; run it separately (Docker or `make serve`).
