from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from api.services.inventory_service import (
    get_inventory_recommendation,
    load_inventory_recommendations,
)

router = APIRouter(prefix="/api/v1/inventory", tags=["Inventory"])


class InventoryOverrideRequest(BaseModel):
    store_nbr: int = Field(ge=1, le=54)
    family: str = Field(min_length=1)
    stock_on_hand: float | None = Field(default=None, ge=0.0)
    lead_time_days: int = Field(default=7, ge=1, le=60)
    review_period_days: int = Field(default=7, ge=1, le=60)
    holding_cost_per_unit: float = Field(default=0.5, ge=0.0)
    stockout_cost_per_unit: float = Field(default=4.0, ge=0.0)
    forecast_model: str = Field(default="ensemble")


@router.get("/status")
def inventory_status():
    return {"module": "inventory", "status": "operational"}


@router.get("/summary")
def inventory_summary():
    try:
        df = load_inventory_recommendations()
        return {
            "total_profiles": int(len(df)),
            "active_90d_profiles": int((df["activity_status"] == "active_90d").sum()),
            "fallback_profiles": int((df["activity_status"] == "low_activity_fallback").sum()),
            "critical_profiles": int((df["inventory_status"] == "Critical").sum()),
            "reorder_profiles": int((df["inventory_status"] == "Reorder").sum()),
            "healthy_profiles": int((df["inventory_status"] == "Healthy").sum()),
            "total_recommended_units": float(df["recommended_order_qty"].sum()),
            "simulation": True,
            "policy": {
                "lead_time_days": 7,
                "review_period_days": 7,
                "service_level": 0.95,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/profiles")
def inventory_profiles(
    status: str | None = Query(default=None),
    store_nbr: int | None = Query(default=None, ge=1, le=54),
    family: str | None = Query(default=None),
):
    try:
        df = load_inventory_recommendations()

        if status and status != "All":
            if status not in ["Critical", "Reorder", "Healthy"]:
                raise HTTPException(status_code=400, detail="Invalid inventory status")
            df = df[df["inventory_status"] == status]

        if store_nbr is not None:
            df = df[df["store_nbr"] == store_nbr]

        if family:
            df = df[df["family"].str.upper() == family.upper()]

        return {
            "total": int(len(df)),
            "simulation": True,
            "records": df.to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recommendation")
def inventory_recommendation(
    store_nbr: int,
    family: str,
    stock_on_hand: float | None = Query(default=None, ge=0.0),
    lead_time_days: int = Query(default=7, ge=1, le=60),
    holding_cost_per_unit: float = Query(default=0.5, ge=0.0),
    stockout_cost_per_unit: float = Query(default=4.0, ge=0.0),
):
    try:
        return get_inventory_recommendation(
            store_nbr=store_nbr,
            family=family,
            stock_on_hand=stock_on_hand,
            lead_time_days=lead_time_days,
            holding_cost_per_unit=holding_cost_per_unit,
            stockout_cost_per_unit=stockout_cost_per_unit,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/recommendation")
def inventory_recommendation_custom(payload: InventoryOverrideRequest):
    try:
        return get_inventory_recommendation(
            store_nbr=payload.store_nbr,
            family=payload.family,
            stock_on_hand=payload.stock_on_hand,
            lead_time_days=payload.lead_time_days,
            review_period_days=payload.review_period_days,
            holding_cost_per_unit=payload.holding_cost_per_unit,
            stockout_cost_per_unit=payload.stockout_cost_per_unit,
            forecast_model=payload.forecast_model,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
