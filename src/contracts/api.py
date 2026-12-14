"""C8 (API responses & requests) contract using Pydantic v2."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1


class HealthResponse(BaseModel):
    status: str
    storage_ok: bool
    champion: str | None = None
    latest_run_id: str | None = None
    pipeline: dict[str, Any] | None = None


class SeriesItem(BaseModel):
    series_id: str
    store_nbr: int
    family: str


class HistoryPoint(BaseModel):
    date: str
    sales: float


class ForecastPoint(BaseModel):
    date: str
    horizon_step: int = Field(ge=1)
    q10: float
    q50: float
    q90: float


class ForecastResponse(BaseModel):
    series_id: str
    model_version: str
    cutoff: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]


class ContributionItem(BaseModel):
    feature: str
    feature_value: float | None = None
    contribution: float
    signal_source: str
    component: str


class SourceContribution(BaseModel):
    signal_source: str
    contribution: float


class ExplainResponse(BaseModel):
    series_id: str
    date: str
    model_version: str
    base_value: float
    prediction: float
    contributions: list[ContributionItem]
    by_source: list[SourceContribution]
    saliency: list[dict[str, Any]] = Field(default_factory=list)


class GlobalExplainFeature(BaseModel):
    feature: str
    signal_source: str
    mean_abs_contribution: float


class GlobalExplainSource(BaseModel):
    signal_source: str
    share: float


class GlobalExplainResponse(BaseModel):
    schema_version: int = SCHEMA_VERSION
    model_version: str
    method: str
    by_feature: list[GlobalExplainFeature]
    by_source: list[GlobalExplainSource]


class AdaptationRunRequest(BaseModel):
    strategy: Literal["adapter_refit", "lgbm_refit"]
    as_of: str
    dry_run: bool = True


class AdaptationJobCreated(BaseModel):
    job_id: str


class AdaptationJobStatus(BaseModel):
    status: str
    decision: dict[str, Any] | None = None


class MonitoringErrorsResponse(BaseModel):
    as_of: str
    n_rows: int
    mean_wql: float
    mean_ae: float
    coverage_80: float
    wape: float | None = None
    smape: float | None = None


class SeriesErrorItem(BaseModel):
    series_id: str
    wql: float
    mae: float
    coverage_80: float
    wape: float | None = None
    smape: float | None = None


class InventoryRecommendationItem(BaseModel):
    series_id: str
    reorder_point: float
    safety_stock: float
    order_qty: float


class InventoryRecommendationsResponse(BaseModel):
    run_id: str
    items: list[InventoryRecommendationItem]


class InventorySummaryResponse(BaseModel):
    n_series: int
    total_recommended_order: float
    avg_safety_stock: float


class AdaptationEventItem(BaseModel):
    decision_id: str
    as_of: str
    strategy: str
    promoted: bool
    reason: str
    tier: int | None = None
    action: str | None = None
    rollback_of: str | None = None


class MetricEntry(BaseModel):
    value: float | None = None
    unit: str
    status: Literal["ok", "unavailable", "not_applicable"]
    reason: str | None = None


class MetricPayload(BaseModel):
    scope: Literal["latest_run", "backtest_mean", "holdout", "selection"]
    dataset: str
    run_id: str | None = None
    n_series: int
    n_rows: int
    metrics: dict[str, MetricEntry]


class AvailabilityEnvelope(BaseModel):
    status: Literal["ok", "unavailable"]
    reason: str | None = None
    dataset: str
    items: list[Any] = []


class DatasetSpecItem(BaseModel):
    dataset_id: str
    freq: str
    horizon: int
    season_length: int
    holdout_cutoff: str


class DatasetsResponse(BaseModel):
    datasets: list[DatasetSpecItem]


class TierErrorItem(BaseModel):
    tier: str
    n_series: int
    wql: float
    wape: float
    smape: float
    coverage_80: float


class MonitoringErrorsByTierResponse(BaseModel):
    dataset_id: str = "favorita"
    as_of: str
    tiers: list[TierErrorItem]


class LevelErrorItem(BaseModel):
    level: str
    wql: float
    wape: float
    coverage_80: float


class MonitoringErrorsByLevelResponse(BaseModel):
    dataset_id: str = "favorita"
    as_of: str
    levels: list[LevelErrorItem]
