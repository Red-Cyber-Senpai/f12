from fastapi import APIRouter, HTTPException, Query
from api.services.dataset_service import get_dataset_catalog, get_external_signals_overview

router = APIRouter(prefix="/api/v1/dataset", tags=["Dataset & Signals"])


@router.get("/catalog")
def dataset_catalog(active_only: bool = Query(default=False)):
    try:
        return get_dataset_catalog(active_only=active_only)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/signals")
def external_signals_status(days: int = Query(default=30, ge=7, le=180), city: str | None = None):
    try:
        return get_external_signals_overview(days=days, city=city)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
