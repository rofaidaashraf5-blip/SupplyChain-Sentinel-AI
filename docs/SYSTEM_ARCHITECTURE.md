# System Architecture

## Layers

1. **Ingestion and storage** (`src/data`): raw CSV -> chunked audit -> cleaned parquet -> relational load.
   The schema is portable (PostgreSQL / SQLite) with explicit `is_synthetic` provenance flags.
2. **Feature engineering** (`src/features`): leakage-safe feature builders shared by training and inference.
3. **Modelling** (`src/models`): four training pipelines that write joblib artifacts and metrics JSON.
4. **Risk engine** (`src/risk`): combines model outputs into one index, writes `risk_scores` and `alerts`.
5. **Optimisation** (`src/optimization`): multi-criteria scoring plus a MILP allocation model (OR-Tools).
6. **Retrieval and assistant** (`src/rag`): corpus generated from the database and reports, TF-IDF index,
   intent routing, fact computation, optional LLM with a numeric guard.
7. **Serving** (`backend`): FastAPI routers, Pydantic schemas, cached loaders, timing middleware.
8. **Presentation** (`frontend`): Streamlit pages that read the same services the API uses.

## Key design decisions

| Decision | Reason |
|---|---|
| Chronological splits everywhere | Random splits leak the future in time-ordered data |
| Thresholds chosen on validation, never test | Prevents optimistic operating points |
| Isotonic/Platt calibration on a validation slice | Probabilities are shown to users; they must be calibrated |
| Shipping-mode baseline reported next to every delay model | The dataset's dominant signal must be visible, not hidden by a strong-looking metric |
| Supplier and inventory layers labelled synthetic | The public dataset cannot support them; honesty beats a fake result |
| Weighted index with component metadata | Users can see which signal drove a score and that the total is not a probability |
| Facts computed before text | The assistant physically cannot introduce a number that is not in the facts |
| OR-Tools MILP with hard constraints | "Never recommend a supplier that cannot meet capacity" is a constraint, not a preference |

## Data flow at request time

```
GET /api/v1/suppliers
  -> backend.api.intelligence -> backend.services.loader (cached)
  -> SQL on risk_scores + suppliers
  -> Pydantic response
```

```
POST /api/v1/assistant/query
  -> intent classification -> fact functions (SQL, artifacts)
  -> RAG retrieval (TF-IDF)
  -> template answer -> optional LLM rewrite -> numeric guard -> response with references
```

## Failure behaviour

- Missing model artifact: the endpoint raises a clear error; `/health` lists which artifacts are present.
- No LLM credentials: the assistant uses the deterministic template and says so.
- Infeasible allocation: the solver reports `capacity_gap` instead of failing silently.
- Missing component in the risk index: weights are renormalised over available components.
