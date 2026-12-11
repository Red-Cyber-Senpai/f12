from fastapi import APIRouter, HTTPException, Query
from api.services.explainability_service import (
    get_prediction_explanation,
    get_global_explanations,
)

router = APIRouter(
    prefix="/api/v1/explainability",
    tags=["Explainability"],
)


@router.get("/status")
def explainability_status():
    return {"module": "explainability", "status": "operational"}


@router.get("/predict")
def explain_prediction_api(
    store_nbr: int,
    family: str,
    forecast_date: str,
    onpromotion: int = Query(default=0, ge=0, le=1),
    model: str = Query(default="lightgbm"),
):
    try:
        return get_prediction_explanation(
            store_nbr, family, forecast_date, onpromotion, model_name=model
        )
    except ValueError as e:
        message = str(e)
        status_code = 404 if "combination not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/global")
def global_explainability_api():
    try:
        return get_global_explanations()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
