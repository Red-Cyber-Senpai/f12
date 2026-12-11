
from fastapi import APIRouter

router = APIRouter(prefix="/api/v1/system", tags=["System"])

@router.get("/status")
def system_status():
    return {
        "project": "F12",
        "system": "Self-Evolving Retail Demand Forecasting",
        "status": "operational",
        "api_version": "v1"
    }
