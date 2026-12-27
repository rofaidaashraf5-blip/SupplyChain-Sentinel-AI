"""Decision, optimisation and assistant endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.models import AssistantRequest, RecommendationRequest
from backend.services import loader
from src.optimization.recommender import SCENARIOS, recommend

router = APIRouter(tags=["decisions"])


@router.post("/api/v1/decisions/recommend")
def decisions_recommend(payload: RecommendationRequest) -> dict:
    res = recommend(payload.product_card_id, payload.demand)
    if "error" in res:
        raise HTTPException(status_code=404, detail=res["error"])
    if payload.scenario:
        if payload.scenario not in SCENARIOS:
            raise HTTPException(status_code=422, detail=f"scenario must be one of {SCENARIOS}")
        res["scenarios"] = [s for s in res["scenarios"] if s["scenario"] == payload.scenario]
    return res


@router.post("/api/v1/assistant/query")
def assistant_query(payload: AssistantRequest) -> dict:
    return loader.assistant().answer(payload.question, k=payload.k)
