"""FastAPI /api/v1/inventory routes (B5.1)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.api.services import inventory_service
from src.contracts.api import InventoryRecommendationsResponse, InventorySummaryResponse

router = APIRouter(prefix="/api/v1/inventory", tags=["inventory"])


@router.get("/recommendations", response_model=InventoryRecommendationsResponse)
def recommendations(
    service_level: float = Query(default=0.95, ge=0.5, le=0.999),
    lead_time_days: int = Query(default=7, ge=1, le=28),
    limit: int = Query(default=100, ge=1, le=5000),
) -> InventoryRecommendationsResponse:
    try:
        return inventory_service.get_recommendations(
            service_level=service_level,
            lead_time_days=lead_time_days,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/summary", response_model=InventorySummaryResponse)
def summary(
    service_level: float = Query(default=0.95, ge=0.5, le=0.999),
    lead_time_days: int = Query(default=7, ge=1, le=28),
) -> InventorySummaryResponse:
    try:
        return inventory_service.get_summary(
            service_level=service_level,
            lead_time_days=lead_time_days,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
