"""FastAPI /api/v1 routes conforming to C8 contracts."""

from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Query

from src.contracts import ContractError
from src.contracts.api import (
    DatasetsResponse,
    ExplainResponse,
    ForecastResponse,
    GlobalExplainResponse,
    HealthResponse,
    MonitoringErrorsByLevelResponse,
    MonitoringErrorsByTierResponse,
    SeriesItem,
)
from src.api.services import storage_reader

router = APIRouter(prefix="/api/v1", tags=["v1"])


@router.get("/datasets", response_model=DatasetsResponse)
def datasets() -> DatasetsResponse:
    return storage_reader.get_datasets()


@router.get("/health", response_model=HealthResponse)
def health(dataset: str = Query(default="favorita")) -> HealthResponse:
    try:
        storage_reader.get_spec(dataset)
    except ContractError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return storage_reader.get_health(dataset=dataset)


@router.get("/series", response_model=list[SeriesItem])
def series(
    store_nbr: int | None = Query(default=None),
    family: str | None = Query(default=None),
    dataset: str = Query(default="favorita"),
) -> list[SeriesItem]:
    try:
        return storage_reader.list_series(store_nbr=store_nbr, family=family, dataset=dataset)
    except (FileNotFoundError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/forecast/{series_id:path}", response_model=ForecastResponse)
def forecast(
    series_id: str,
    run_id: str = Query(default="latest"),
    history_days: int = Query(default=90, ge=0, le=3650),
    dataset: str = Query(default="favorita"),
) -> ForecastResponse:
    try:
        return storage_reader.get_forecast(
            series_id=unquote(series_id),
            run_id=run_id,
            history_days=history_days,
            dataset=dataset,
        )
    except (FileNotFoundError, KeyError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/explain/global", response_model=GlobalExplainResponse)
def explain_global(dataset: str = Query(default="favorita")) -> GlobalExplainResponse:
    try:
        return storage_reader.get_global_explain(dataset=dataset)
    except (FileNotFoundError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/explain/{series_id:path}", response_model=ExplainResponse)
def explain_local(
    series_id: str,
    date: str | None = Query(default=None),
    dataset: str = Query(default="favorita"),
) -> ExplainResponse:
    try:
        return storage_reader.get_local_explain(
            series_id=unquote(series_id),
            target_date=date,
            dataset=dataset,
        )
    except (FileNotFoundError, KeyError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/models")
def models(dataset: str = Query(default="favorita")) -> dict[str, Any]:
    try:
        return storage_reader.get_models(dataset=dataset)
    except (FileNotFoundError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/adaptation/events")
def adaptation_events(limit: int = Query(default=50, ge=1, le=500)) -> list[dict[str, Any]]:
    return storage_reader.get_adaptation_events(limit=limit)


@router.get("/adaptation/replay-summary")
def adaptation_replay_summary() -> dict[str, Any]:
    return storage_reader.get_replay_summary()


@router.get("/pipeline/status")
def pipeline_status() -> dict[str, Any]:
    return storage_reader.get_pipeline_status()


@router.get("/monitoring/drift")
def monitoring_drift(as_of: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        return storage_reader.get_drift_report(as_of=as_of)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/monitoring/errors/by-tier", response_model=MonitoringErrorsByTierResponse)
def monitoring_errors_by_tier(dataset: str = Query(default="favorita")) -> MonitoringErrorsByTierResponse:
    try:
        return storage_reader.get_errors_by_tier(dataset=dataset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/monitoring/errors/by-level", response_model=MonitoringErrorsByLevelResponse)
def monitoring_errors_by_level(dataset: str = Query(default="favorita")) -> MonitoringErrorsByLevelResponse:
    try:
        return storage_reader.get_errors_by_level(dataset=dataset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/monitoring/errors/by-fold")
def monitoring_errors_by_fold(
    dataset: str = Query(default="favorita"),
    model: str = Query(default="ensemble_v2"),
) -> dict[str, Any]:
    return storage_reader.get_errors_by_fold(dataset=dataset, model=model)


@router.get("/monitoring/errors/worst")
def monitoring_worst_errors(
    limit: int = Query(default=15, ge=1, le=200),
    as_of: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    try:
        return storage_reader.get_worst_series_errors(limit=limit, as_of=as_of)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/monitoring/errors/series/{series_id:path}")
def monitoring_series_error(
    series_id: str,
    as_of: str | None = Query(default=None),
    dataset: str = Query(default="favorita"),
) -> dict[str, Any]:
    try:
        return storage_reader.get_series_error(series_id=unquote(series_id), as_of=as_of, dataset=dataset)
    except (FileNotFoundError, KeyError) as exc:
        if dataset != "favorita":
            return {
                "series_id": unquote(series_id),
                "dataset": dataset,
                "status": "unavailable",
                "reason": str(exc),
                "wape": None,
                "wql": None,
                "mae": None,
            }
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/monitoring/errors")
def monitoring_errors(
    as_of: str | None = Query(default=None),
    dataset: str = Query(default="favorita"),
) -> dict[str, Any]:
    try:
        return storage_reader.get_error_summary(as_of=as_of, dataset=dataset)
    except (FileNotFoundError, ContractError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/signals")
def signals_status() -> dict[str, Any]:
    try:
        return storage_reader.get_signals_status()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/signals/ablation")
def signals_ablation(dataset: str = Query(default="favorita")) -> dict[str, Any]:
    try:
        return storage_reader.get_signal_ablation(dataset=dataset)
    except ContractError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/signals/compare")
def signals_compare() -> dict[str, Any]:
    return storage_reader.get_signals_compare()


@router.get("/signals/{series_id:path}")
def series_signals(
    series_id: str,
    days: int = Query(default=90, ge=1, le=3650),
    dataset: str = Query(default="favorita"),
) -> dict[str, Any]:
    try:
        if dataset == "favorita":
            return storage_reader.get_series_signals(series_id=unquote(series_id), days=days)
        return storage_reader.get_series_signals(series_id=unquote(series_id), days=days, dataset=dataset)
    except (FileNotFoundError, KeyError) as exc:
        if dataset != "favorita":
            return {
                "series_id": unquote(series_id),
                "dataset": dataset,
                "status": "unavailable",
                "reason": str(exc),
                "points": [],
            }
        raise HTTPException(status_code=404, detail=str(exc)) from exc
