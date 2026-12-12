"""Task A3.4: Final holdout evaluation, champion promotion, and production artifact publishing."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.contracts.errors import validate_errors_frame
from src.contracts.explain import validate_global_explanations, validate_local_explanations
from src.contracts.forecasting import (
    HORIZON,
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.contracts.registry import ModelRecord
from src.evaluation.errors import score_forecasts
from src.evaluation.metrics import compute_metrics
from src.explainability.explainability_engine import explain_batch
from src.forecasting.base import resolve_uri
from src.forecasting.conformal_calibrator import CALIBRATOR_FILENAME, ConformalCalibrator
from src.forecasting.ensemble_router import EnsembleRouter
from src.forecasting.factory import build_forecaster
from src.forecasting.features import mask_panel_for_inference
from src.registry.registry import get_model, promote, register


def _atomic_write_bytes(uri: str, data: bytes) -> None:
    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_a34_")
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
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_a34_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _score_holdout(forecasts: pd.DataFrame, panel: pd.DataFrame, cutoff: date, horizon: int) -> dict[str, float]:
    eval_end = cutoff + timedelta(days=horizon)
    gt = panel[(panel["_date"] > cutoff) & (panel["_date"] <= eval_end)][
        ["series_id", "_date", "sales"]
    ].rename(columns={"_date": "date", "sales": "y"})
    fc = forecasts.copy()
    fc["date"] = pd.to_datetime(fc["date"]).dt.date
    merged = fc.merge(gt, on=["series_id", "date"], how="inner")
    if merged.empty:
        return {}
    return compute_metrics(merged)


def run_a34_publish(
    panel_version: str = "v1",
    cutoff: date = date(2017, 7, 18),
    horizon: int = HORIZON,
    run_id: str = "20170718T0000-champion",
    model_version: str = "ensemble-v1",
    base_forecasts_dir: str = "f12://experiments/a34_holdout/base_forecasts",
    stage: str = "publish",
    max_series: int | None = None,
    output_csv: str | Path = "experiments/a34_holdout.csv",
) -> pd.DataFrame:
    """Run A3.4 holdout evaluation and publish C3/C4/C5/C7 production artifacts."""
    panel_path = resolve_uri(f"f12://processed/panel/{panel_version}/panel.parquet")
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    base_root = resolve_uri(base_forecasts_dir)
    obs_panel = panel[panel["_date"] <= cutoff].drop(columns=["_date"])
    inf_panel = mask_panel_for_inference(panel.drop(columns=["_date"]), cutoff=cutoff, horizon=horizon)

    if stage in ("base_fm", "all"):
        for fm_name in ("timesfm", "chronos_bolt"):
            fm = build_forecaster(fm_name)
            fm_fc = fm.predict(inf_panel, cutoff=cutoff, horizon=horizon, series_ids=series_ids)
            validate_forecast_frame(fm_fc)
            _atomic_write_parquet(fm_fc, base_root / fm_name / f"{cutoff.isoformat()}.parquet")
        if stage == "base_fm":
            return pd.DataFrame()

    # Stage: publish
    timesfm_fc = pd.read_parquet(base_root / "timesfm" / f"{cutoff.isoformat()}.parquet")
    chronos_fc = pd.read_parquet(base_root / "chronos_bolt" / f"{cutoff.isoformat()}.parquet")
    if series_ids is not None:
        timesfm_fc = timesfm_fc[timesfm_fc["series_id"].isin(series_ids)].copy()
        chronos_fc = chronos_fc[chronos_fc["series_id"].isin(series_ids)].copy()

    lgbm = build_forecaster("lgbm_quantile", version="lgbm-holdout-v1")
    lgbm.fit(obs_panel, train_end=cutoff)
    lgbm_fc = lgbm.predict(inf_panel, cutoff=cutoff, horizon=horizon, series_ids=series_ids)
    validate_forecast_frame(lgbm_fc)

    ens_dir = resolve_uri(f"f12://models/ensemble/{model_version}")
    if (ens_dir / "model.joblib").exists():
        router = EnsembleRouter.load(str(ens_dir))
    else:
        router = EnsembleRouter(version=model_version, horizon=horizon)

    comp_eval = {
        "timesfm": timesfm_fc,
        "chronos_bolt": chronos_fc,
        "lgbm_quantile": lgbm_fc,
    }
    ens_fc = router.predict(
        inf_panel, cutoff=cutoff, horizon=horizon, series_ids=series_ids, component_forecasts=comp_eval
    )
    validate_forecast_frame(ens_fc)

    if (ens_dir / CALIBRATOR_FILENAME).exists():
        calibrator = ConformalCalibrator.load(str(ens_dir))
        cal_fc = calibrator.calibrate(ens_fc, panel=obs_panel)
    else:
        cal_fc = ens_fc.copy()
    validate_forecast_frame(cal_fc)

    # Score all models on holdout
    holdout_rows = []
    for name, df in (
        ("timesfm", timesfm_fc),
        ("chronos_bolt", chronos_fc),
        ("lgbm_quantile", lgbm_fc),
        ("ensemble", ens_fc),
        ("ensemble+conformal", cal_fc),
    ):
        m = _score_holdout(df, panel, cutoff, horizon)
        holdout_rows.append({"model": name, "cutoff": cutoff.isoformat(), **m})

    holdout_df = pd.DataFrame(holdout_rows)
    out_csv_path = Path(output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_df.to_csv(out_csv_path, index=False)

    # Publish C3 forecasts
    forecasts_uri = f"f12://predictions/{run_id}/forecasts.parquet"
    _atomic_write_parquet(cal_fc, resolve_uri(forecasts_uri))

    # Publish C5 errors
    errors_df, _ = score_forecasts(cal_fc, panel.drop(columns=["_date"]))
    validate_errors_frame(errors_df)
    _atomic_write_parquet(errors_df, resolve_uri(f"f12://monitoring/errors/{cutoff.isoformat()}.parquet"))

    # Publish C7 explanations (using LGBM TreeSHAP aligned to champion forecasts)
    local_df, global_dict = explain_batch(
        model_version=model_version,
        cutoff=cutoff,
        series_ids=series_ids,
        model=lgbm,
        panel=obs_panel,
        forecasts=cal_fc,
    )
    validate_local_explanations(local_df, forecasts=cal_fc)
    validate_global_explanations(global_dict)

    explanations_uri = f"f12://explanations/{run_id}/"
    _atomic_write_parquet(local_df, resolve_uri(f"{explanations_uri}local.parquet"))
    _atomic_write_bytes(
        f"{explanations_uri}global.json",
        (json.dumps(global_dict, indent=2) + "\n").encode("utf-8"),
    )

    # Publish LATEST.json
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
        "f12://predictions/LATEST.json",
        (json.dumps(pointer.to_dict(), indent=2) + "\n").encode("utf-8"),
    )

    # Register & promote champion in C4 registry
    champ_metrics = holdout_rows[-1]
    try:
        get_model(model_version)
    except KeyError:
        register(
            ModelRecord(
                version=model_version,
                model_type="ensemble",
                components=["timesfm", "chronos_bolt", "lgbm_quantile"],
                artifact_uri=f"f12://models/ensemble/{model_version}/",
                panel_version=panel_version,
                train_end=cutoff.isoformat(),
                status="challenger",
                metrics={
                    k: float(champ_metrics[k])
                    for k in ("wql", "mae", "rmse", "coverage_80")
                    if k in champ_metrics
                },
                created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                notes="A3.4 holdout champion",
            )
        )
    promote(model_version, reason="A3.4 final holdout promotion")

    return holdout_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A3.4 holdout evaluation and publish artifacts.")
    parser.add_argument("--panel-version", default="v1")
    parser.add_argument("--cutoff", default="2017-07-18")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--run-id", default="20170718T0000-champion")
    parser.add_argument("--model-version", default="ensemble-v1")
    parser.add_argument("--base-forecasts-dir", default="f12://experiments/a34_holdout/base_forecasts")
    parser.add_argument("--stage", choices=["base_fm", "publish", "all"], default="publish")
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--output-csv", default="experiments/a34_holdout.csv")
    args = parser.parse_args()

    df = run_a34_publish(
        panel_version=args.panel_version,
        cutoff=date.fromisoformat(args.cutoff),
        horizon=args.horizon,
        run_id=args.run_id,
        model_version=args.model_version,
        base_forecasts_dir=args.base_forecasts_dir,
        stage=args.stage,
        max_series=args.max_series,
        output_csv=args.output_csv,
    )
    if not df.empty:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
