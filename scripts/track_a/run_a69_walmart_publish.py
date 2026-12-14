"""Task A6.9: Publish live Walmart champion artifacts (C3, C4, C5, C7)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.contracts.dataset import get_spec
from src.contracts.errors import validate_errors_frame
from src.contracts.explain import validate_global_explanations, validate_local_explanations
from src.contracts.forecasting import (
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.contracts.registry import ModelRecord
from src.evaluation.errors import score_forecasts
from src.evaluation.masking import mask_future
from src.explainability.explainability_engine import explain_batch
from src.forecasting.base import resolve_uri
from src.forecasting.factory import build_forecaster
from src.registry.registry import get_model, load_registry, promote, register


def _atomic_write_bytes(uri: str, data: bytes) -> None:
    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_a69_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_a69_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_a69_walmart_publish(
    model_name: str = "timesfm",
    cutoff: date = date(2012, 7, 27),
    horizon: int = 13,
    run_id: str = "20120727T0000-walmart-champion",
    max_series: int | None = None,
) -> dict[str, Any]:
    """Generate and publish Walmart holdout C3, C4, C5, and C7 artifacts."""
    spec = get_spec("walmart")
    panel = pd.read_parquet(resolve_uri("f12://processed/panel/walmart/v1/panel.parquet"))
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    raw_panel = panel.drop(columns=["_date"])
    obs_panel = panel[panel["_date"] <= cutoff].drop(columns=["_date"])
    inf_panel = mask_future(raw_panel, cutoff=cutoff, horizon=horizon, spec=spec)

    forecaster = build_forecaster(model_name)
    forecaster.fit(obs_panel, train_end=cutoff)
    forecasts = forecaster.predict(
        inf_panel, cutoff=cutoff, horizon=horizon, series_ids=series_ids
    )
    validate_forecast_frame(forecasts)

    forecasts_uri = f"f12://predictions/walmart/{run_id}/forecasts.parquet"
    _atomic_write_parquet(forecasts, resolve_uri(forecasts_uri))

    panel_for_err = raw_panel if "family" in raw_panel.columns else raw_panel.assign(
        family=raw_panel["dept"].astype(str) if "dept" in raw_panel.columns else "ALL"
    )
    if "weight" not in panel_for_err.columns and "is_holiday" in panel_for_err.columns:
        panel_for_err = panel_for_err.assign(
            weight=panel_for_err["is_holiday"].fillna(0).astype(int).map(lambda x: 5.0 if x == 1 else 1.0)
        )
    errors_df, summary = score_forecasts(forecasts, panel_for_err)
    validate_errors_frame(errors_df)
    _atomic_write_parquet(
        errors_df,
        resolve_uri(f"f12://monitoring/errors/walmart/{cutoff.isoformat()}.parquet"),
    )

    # Fit fast lgbm_quantile for C7 TreeSHAP explanations aligned to champion forecasts
    lgbm_exp = build_forecaster("lgbm_quantile", horizon=horizon, n_estimators=20)
    lgbm_exp.fit(obs_panel, train_end=cutoff)
    model_version = getattr(forecaster, "version", f"walmart-{model_name}-v1")
    local_df, global_dict = explain_batch(
        model_version=model_version,
        cutoff=cutoff,
        series_ids=series_ids,
        model=lgbm_exp,
        panel=obs_panel,
        forecasts=forecasts,
    )
    validate_local_explanations(local_df, forecasts=forecasts)
    validate_global_explanations(global_dict)

    explanations_uri = f"f12://explanations/walmart/{run_id}/"
    _atomic_write_parquet(local_df, resolve_uri(f"{explanations_uri}local.parquet"))
    _atomic_write_bytes(
        f"{explanations_uri}global.json",
        (json.dumps(global_dict, indent=2) + "\n").encode("utf-8"),
    )

    now_utc = datetime.now(timezone.utc)
    pointer = LatestPointer(
        run_id=run_id,
        model_version=model_version,
        cutoff=cutoff.isoformat(),
        horizon=horizon,
        created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        forecasts_uri=forecasts_uri,
        explanations_uri=explanations_uri,
    )
    validate_latest_pointer(pointer)
    _atomic_write_bytes(
        "f12://predictions/walmart/LATEST.json",
        (json.dumps(pointer.to_dict(), indent=2) + "\n").encode("utf-8"),
    )

    reg_ver = f"walmart-{model_name}-v1"
    reg = load_registry()
    has_other_champion = reg.champion is not None and reg.champion != reg_ver
    try:
        get_model(reg_ver)
    except KeyError:
        register(
            ModelRecord(
                version=reg_ver,
                model_type=model_name,
                artifact_uri=f"f12://models/walmart/{reg_ver}/",
                panel_version="walmart/v1",
                train_end=cutoff.isoformat(),
                status="challenger",
                dataset_id="walmart",
                metrics={
                    k: float(summary[k])
                    for k in ("wql", "wape", "mae", "rmse", "coverage_80", "wmae")
                    if k in summary
                },
                created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                notes="dataset_id=walmart; A6.9 champion",
            )
        )
    if not has_other_champion:
        promote(reg_ver, reason="A6.9 Walmart holdout champion")

    return {"run_id": run_id, "model_version": model_version, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish Walmart champion artifacts (A6.9).")
    parser.add_argument("--model", default="timesfm")
    parser.add_argument("--cutoff", default="2012-07-27")
    parser.add_argument("--horizon", type=int, default=13)
    parser.add_argument("--run-id", default="20120727T0000-walmart-champion")
    parser.add_argument("--max-series", type=int, default=None)
    args = parser.parse_args()

    res = run_a69_walmart_publish(
        model_name=args.model,
        cutoff=date.fromisoformat(args.cutoff),
        horizon=args.horizon,
        run_id=args.run_id,
        max_series=args.max_series,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
