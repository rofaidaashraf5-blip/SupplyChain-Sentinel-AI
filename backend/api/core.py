"""Health, overview and model-performance endpoints."""
from __future__ import annotations

from fastapi import APIRouter

from backend.schemas.models import HealthResponse
from backend.services import loader
from src.utils.config import settings

router = APIRouter(tags=["core"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    loaded = []
    for name in ("shipment_delay", "shipment_delay_regressor", "supplier_risk", "demand_forecast", "rag_index"):
        if (settings.models_dir / f"{name}.joblib").exists():
            loaded.append(name)
    db = "postgresql" if settings.sqlalchemy_url().startswith("postgres") else "sqlite"
    return HealthResponse(status="ok", database=db, models_loaded=loaded,
                          llm_provider=settings.llm_provider)


@router.get("/api/v1/overview/kpis")
def overview_kpis() -> dict:
    return loader.kpis()


@router.get("/api/v1/overview/risk-trend")
def overview_trend(months: int = 12) -> dict:
    return {"months": loader.risk_trend(months)}


@router.get("/api/v1/models/performance")
def model_performance() -> dict:
    reps = loader.reports()
    out = {}
    sd = reps.get("shipment_delay", {})
    if sd:
        best = sd.get("best_classifier")
        out["shipment_delay"] = {
            "best_model": best,
            "test": sd.get("classification", {}).get(best, {}).get("test"),
            "calibrated": sd.get("calibrated_metrics"),
            "baseline_shipping_mode_only": sd.get("baseline_shipping_mode_only"),
            "candidates": {k: v.get("test") for k, v in sd.get("classification", {}).items()},
            "regression": sd.get("regression"),
            "feature_importance": sd.get("feature_importance_shap"),
        }
    sr = reps.get("supplier_risk", {})
    if sr:
        out["supplier_risk"] = {
            "best_model": sr.get("best_model"),
            "models": {k: v.get("test") for k, v in sr.get("models", {}).items()},
            "base_rate_test": sr.get("base_rate_test"),
            "feature_importance": sr.get("feature_importance_shap"),
            "data_is_synthetic": sr.get("data_is_synthetic"),
        }
    df = reps.get("demand_forecast", {})
    if df:
        out["demand_forecast"] = {"best_model": df.get("best_model"), "aggregate": df.get("aggregate"),
                                  "series": df.get("series")}
    ad = reps.get("anomaly_detection", {})
    if ad:
        out["anomaly_detection"] = {"controlled_evaluation": ad.get("controlled_evaluation"),
                                    "real_data_flags": ad.get("real_data_flags")}
    return out
