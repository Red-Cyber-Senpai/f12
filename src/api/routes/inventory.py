"""FastAPI /api/v1/inventory routes (B5.1)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.api.services import inventory_service
from src.contracts import ContractError
from src.contracts.api import InventoryRecommendationsResponse, InventorySummaryResponse

router = APIRouter(prefix="/api/v1/inventory", tags=["inventory"])


@router.get("/recommendations", response_model=InventoryRecommendationsResponse)
def recommendations(
    service_level: float = Query(default=0.95, ge=0.5, le=0.999),
    lead_time_days: int = Query(default=7, ge=1, le=28),
    lead_time_periods: int | None = Query(default=None, ge=1, le=52),
    limit: int = Query(default=100, ge=1, le=5000),
    dataset: str = Query(default="favorita"),
) -> InventoryRecommendationsResponse:
    try:
        effective_lead = lead_time_periods if lead_time_periods is not None else lead_time_days
        return inventory_service.get_recommendations(
            service_level=service_level,
            lead_time_days=effective_lead,
            limit=limit,
            dataset=dataset,
        )
    except (FileNotFoundError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/summary", response_model=InventorySummaryResponse)
def summary(
    service_level: float = Query(default=0.95, ge=0.5, le=0.999),
    lead_time_days: int = Query(default=7, ge=1, le=28),
    lead_time_periods: int | None = Query(default=None, ge=1, le=52),
    dataset: str = Query(default="favorita"),
) -> InventorySummaryResponse:
    try:
        effective_lead = lead_time_periods if lead_time_periods is not None else lead_time_days
        return inventory_service.get_summary(
            service_level=service_level,
            lead_time_days=effective_lead,
            dataset=dataset,
        )
    except (FileNotFoundError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
