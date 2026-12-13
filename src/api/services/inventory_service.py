"""Storage-backed inventory recommendation service with LRU caching (B5.1)."""

from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd

from src.common import storage
from src.contracts.dataset import get_spec, predictions_latest_uri, resolve_dataset_uri
from src.contracts.api import (
    InventoryRecommendationItem,
    InventoryRecommendationsResponse,
    InventorySummaryResponse,
)
from src.inventory.inventory_engine import InventoryParams, compute_recommendations


def _env_key() -> tuple[str, str]:
    return (
        os.environ.get("F12_OFFLINE", ""),
        os.environ.get("F12_DATA_ROOT", ""),
    )


@lru_cache(maxsize=16)
def _compute_cached(
    run_id: str,
    forecasts_uri: str,
    service_level: float,
    lead_time_days: int,
    env_key: tuple[str, str],
) -> pd.DataFrame:
    del run_id, env_key
    forecasts_df = pd.read_parquet(storage.resolve(forecasts_uri))
    params = InventoryParams(
        service_level=service_level,
        lead_time_days=lead_time_days,
    )
    rec = compute_recommendations(forecasts_df, params=params)
    rec["order_qty"] = (rec["order_up_to"] - rec["on_hand"]).clip(lower=0.0)
    return rec.sort_values("stockout_risk", ascending=False).reset_index(drop=True)


def _latest_run(dataset: str = "favorita") -> tuple[str, str]:
    latest_uri = resolve_dataset_uri(
        dataset,
        predictions_latest_uri(dataset),
        "f12://predictions/LATEST.json",
    )
    if not storage.exists(latest_uri):
        raise FileNotFoundError(f"LATEST.json not found for '{dataset}'.")
    latest = storage.read_json(latest_uri)
    return str(latest["run_id"]), str(latest["forecasts_uri"])


def get_recommendations(
    *,
    service_level: float = 0.95,
    lead_time_days: int = 7,
    limit: int = 100,
    dataset: str = "favorita",
) -> InventoryRecommendationsResponse:
    spec = get_spec(dataset)
    clamped_lt = min(lead_time_days, spec.horizon)
    run_id, forecasts_uri = _latest_run(dataset)
    rec = _compute_cached(run_id, forecasts_uri, service_level, clamped_lt, _env_key())
    sub = rec.head(limit)
    items = [
        InventoryRecommendationItem(
            series_id=str(r["series_id"]),
            reorder_point=float(r["reorder_point"]),
            safety_stock=float(r["safety_stock"]),
            order_qty=float(r["order_qty"]),
        )
        for _, r in sub.iterrows()
    ]
    return InventoryRecommendationsResponse(run_id=run_id, items=items)


def get_summary(
    *,
    service_level: float = 0.95,
    lead_time_days: int = 7,
    dataset: str = "favorita",
) -> InventorySummaryResponse:
    spec = get_spec(dataset)
    clamped_lt = min(lead_time_days, spec.horizon)
    run_id, forecasts_uri = _latest_run(dataset)
    rec = _compute_cached(run_id, forecasts_uri, service_level, clamped_lt, _env_key())
    return InventorySummaryResponse(
        n_series=int(len(rec)),
        total_recommended_order=float(rec["order_qty"].sum()) if not rec.empty else 0.0,
        avg_safety_stock=float(rec["safety_stock"].mean()) if not rec.empty else 0.0,
    )
