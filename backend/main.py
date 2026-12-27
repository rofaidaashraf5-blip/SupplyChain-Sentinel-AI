"""FastAPI application entry point.

Run locally:  uvicorn backend.main:app --reload --port 8000
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api import core, decisions, intelligence
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("api")

app = FastAPI(
    title="SupplyChain Sentinel AI",
    version="1.0.0",
    description=(
        "Supply chain risk intelligence API: supplier risk, shipment delay prediction, demand "
        "forecasting, anomaly detection, supplier optimisation and a grounded assistant. "
        "Supplier and inventory data are synthetic where the public dataset lacks them; every "
        "response that depends on them says so."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:  # pragma: no cover - safety net
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "internal error", "error": str(exc)})
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": "SupplyChain Sentinel AI", "version": "1.0.0", "docs": "/docs",
            "environment": {"llm_provider": settings.llm_provider,
                            "database": "postgresql" if settings.sqlalchemy_url().startswith("postgres") else "sqlite"}}


app.include_router(core.router)
app.include_router(intelligence.router)
app.include_router(decisions.router)
