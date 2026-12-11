
from fastapi import APIRouter, HTTPException
from api.services.monitoring_service import (
    get_monitoring_summary,
    get_daily_monitoring_metrics
)

router = APIRouter(
    prefix="/api/v1/monitoring",
    tags=["Monitoring"]
)

@router.get("/status")
def monitoring_status():
    return {"module": "monitoring", "status": "operational"}


@router.get("/summary")
def monitoring_summary_api():
    try:
        return get_monitoring_summary()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/daily")
def daily_monitoring_api():
    try:
        return get_daily_monitoring_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
