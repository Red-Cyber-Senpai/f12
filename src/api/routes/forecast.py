from fastapi import APIRouter, HTTPException, Query
from api.services.forecast_service import (
    forecast_demand,
    get_historical_demand,
    get_router,
    MODEL_NAME,
    MODEL_STATUS,
    MODEL_PATH,
)

router = APIRouter(prefix="/api/v1/forecast", tags=["Forecasting"])


@router.get("/status")
def forecast_status():
    router_obj = get_router()
    return {
        "engine": "F12 Multi-Model Forecasting Engine",
        "status": "operational",
        "model": MODEL_NAME,
        "model_status": MODEL_STATUS,
        "model_path": str(MODEL_PATH),
        "available_models": ["ensemble", *router_obj.available_models()],
        "quantiles_supported": ["q10", "q50", "q90"],
    }


@router.get("/history")
def historical_demand(
    store_nbr: int,
    family: str,
    end_date: str,
    days: int = Query(default=30, ge=1, le=365),
):
    try:
        return get_historical_demand(
            store_nbr=store_nbr,
            family=family,
            end_date=end_date,
            days=days,
        )
    except ValueError as e:
        message = str(e)
        status_code = 404 if "combination not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predict")
def predict_demand(
    store_nbr: int,
    family: str,
    forecast_date: str,
    onpromotion: int = Query(default=0, ge=0, le=1),
    horizon: int = Query(default=1, ge=1, le=16),
    model: str = Query(default="ensemble"),
):
    try:
        return forecast_demand(
            store_nbr=store_nbr,
            family=family,
            forecast_date=forecast_date,
            onpromotion=onpromotion,
            horizon=horizon,
            model_name=model,
        )
    except ValueError as e:
        message = str(e)
        status_code = 404 if "combination not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
