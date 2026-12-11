from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from api.security import require_api_key
from api.services.adaptation_service import (
    get_adaptation_history,
    get_adaptation_status,
    get_adaptation_triggers,
    get_candidate_metrics,
    get_model_comparison,
    promote_registered_model,
    rollback_registered_model,
    run_adaptation_cycle,
    run_drift_replay,
    update_adaptation_config,
)

router = APIRouter(prefix="/api/v1/adaptation", tags=["Model Adaptation"])


class AdaptationConfigRequest(BaseModel):
    auto_adapt_enabled: bool


class ReplayRequest(BaseModel):
    inject_market_shock: bool = True


class RunCycleRequest(BaseModel):
    force_retrain: bool = True


@router.get("/status")
def adaptation_status():
    return get_adaptation_status()


@router.get("/triggers")
def adaptation_triggers():
    return get_adaptation_triggers()


@router.get("/metrics")
def adaptation_metrics():
    return get_candidate_metrics()


@router.get("/comparison")
def adaptation_comparison():
    return get_model_comparison()


@router.get("/history")
def adaptation_history():
    return get_adaptation_history()


@router.post("/run", dependencies=[Depends(require_api_key)])
def adaptation_run(payload: RunCycleRequest = RunCycleRequest()):
    try:
        return run_adaptation_cycle(force_retrain=payload.force_retrain)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/replay", dependencies=[Depends(require_api_key)])
def adaptation_replay(payload: ReplayRequest = ReplayRequest()):
    try:
        return run_drift_replay(inject_market_shock=payload.inject_market_shock)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/promote/{version_id}", dependencies=[Depends(require_api_key)])
def adaptation_promote(version_id: str):
    try:
        return promote_registered_model(version_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/rollback", dependencies=[Depends(require_api_key)])
def adaptation_rollback():
    try:
        return rollback_registered_model()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.patch("/config", dependencies=[Depends(require_api_key)])
def adaptation_config(payload: AdaptationConfigRequest):
    try:
        return update_adaptation_config(payload.auto_adapt_enabled)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
