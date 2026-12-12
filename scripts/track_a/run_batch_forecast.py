"""Batch forecast CLI (A1.5 / C3)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.contracts.forecasting import (
    HORIZON,
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.forecasting.base import resolve_uri
from src.forecasting.factory import KNOWN_FORECASTERS, build_forecaster, load_forecaster
from src.forecasting.features import mask_panel_for_inference


def _atomic_write_bytes(uri: str, data: bytes) -> None:
    try:
        from src.common import storage  # type: ignore[import-not-found]

        if hasattr(storage, "publish"):
            storage.publish(uri, data)
            return
    except ImportError:
        pass

    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_bf_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_parquet(df: pd.DataFrame, uri: str) -> None:
    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_pq_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_batch_forecast(
    model_spec: str,
    cutoff: date,
    panel_version: str = "v1",
    horizon: int = HORIZON,
    fit_if_needed: bool = False,
    update_latest: bool = True,
    run_id: str | None = None,
    series_ids: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, LatestPointer]:
    """Run batch forecast for cutoff, validate C3, and publish parquet + LATEST.json."""
    panel_uri = f"f12://processed/panel/{panel_version}/panel.parquet"
    panel_path = resolve_uri(panel_uri)
    panel = pd.read_parquet(panel_path)

    artifact_dir: str | None = None
    if model_spec in KNOWN_FORECASTERS:
        forecaster = build_forecaster(model_spec)
        if fit_if_needed:
            forecaster.fit(panel, train_end=cutoff)
    elif model_spec == "champion":
        from src.registry.registry import get_champion

        rec = get_champion()
        artifact_dir = rec.artifact_uri
        forecaster = load_forecaster(artifact_dir)
    else:
        from src.registry.registry import get_model

        rec = get_model(model_spec)
        artifact_dir = rec.artifact_uri
        forecaster = load_forecaster(artifact_dir)

    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=horizon)
    forecasts = forecaster.predict(
        inf_panel, cutoff=cutoff, horizon=horizon, series_ids=series_ids
    )

    # Optional conformal calibration if calibrator artifact exists beside model
    if artifact_dir is not None:
        from src.forecasting.conformal_calibrator import (
            CALIBRATOR_FILENAME,
            ConformalCalibrator,
        )

        cal_path = resolve_uri(artifact_dir) / CALIBRATOR_FILENAME
        if cal_path.exists():
            calibrator = ConformalCalibrator.load(artifact_dir)
            forecasts = calibrator.calibrate(forecasts, panel=panel)

    validate_forecast_frame(forecasts)

    now_utc = datetime.now(timezone.utc)
    resolved_run_id = run_id or f"{now_utc.strftime('%Y%m%dT%H%M')}-{forecaster.name}"
    forecasts_uri = f"f12://predictions/{resolved_run_id}/forecasts.parquet"
    _atomic_write_parquet(forecasts, forecasts_uri)

    pointer = LatestPointer(
        run_id=resolved_run_id,
        model_version=getattr(forecaster, "version", forecaster.name),
        cutoff=pd.Timestamp(cutoff).date().isoformat(),
        horizon=horizon,
        created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        forecasts_uri=forecasts_uri,
        explanations_uri=None,
    )
    validate_latest_pointer(pointer)

    if update_latest:
        _atomic_write_bytes(
            "f12://predictions/LATEST.json",
            (json.dumps(pointer.to_dict(), indent=2) + "\n").encode("utf-8"),
        )

    return forecasts, pointer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch forecast and publish C3 artifacts.")
    parser.add_argument("--model", required=True, help="Model name, 'champion', or registry version.")
    parser.add_argument("--cutoff", required=True, help="Cutoff date YYYY-MM-DD.")
    parser.add_argument("--panel-version", default="v1", help="Panel version (default: v1).")
    parser.add_argument("--horizon", type=int, default=HORIZON, help="Forecast horizon.")
    parser.add_argument("--fit", action="store_true", help="Fit model on date <= cutoff before predicting.")
    parser.add_argument("--no-latest", action="store_true", help="Do not update predictions/LATEST.json.")
    parser.add_argument("--run-id", default=None, help="Optional explicit run_id.")
    args = parser.parse_args()

    cutoff_date = date.fromisoformat(args.cutoff)
    run_batch_forecast(
        model_spec=args.model,
        cutoff=cutoff_date,
        panel_version=args.panel_version,
        horizon=args.horizon,
        fit_if_needed=args.fit,
        update_latest=not args.no_latest,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
