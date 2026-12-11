"""Tests for ConformalCalibrator (A2.4)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts.forecasting import validate_forecast_frame
from src.forecasting.conformal_calibrator import CALIBRATOR_FILENAME, ConformalCalibrator


def _make_cal_eval_data(
    half_width: float,
    seed: int = 42,
    n_cutoffs: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    families = ["GROCERY I", "BEVERAGES"]
    start = date(2017, 1, 1)

    cal_rows = []
    eval_rows = []
    actual_rows = []

    for c_idx in range(n_cutoffs + 5):
        cutoff = start + timedelta(days=c_idx * 7)
        is_eval = c_idx >= n_cutoffs
        for fam in families:
            sid = f"1__{fam}"
            for step in range(1, 29):
                t_date = cutoff + timedelta(days=step)
                y = float(100.0 + rng.normal(0, 10.0))
                actual_rows.append(
                    {"series_id": sid, "date": t_date, "family": fam, "sales": max(0.0, y)}
                )
                row = {
                    "series_id": sid,
                    "cutoff": cutoff,
                    "date": t_date,
                    "horizon_step": step,
                    "model_name": "dummy",
                    "model_version": "d-1",
                    "q10": max(0.0, 100.0 - half_width),
                    "q50": 100.0,
                    "q90": 100.0 + half_width,
                    "mean": 100.0,
                }
                if is_eval:
                    eval_rows.append(row)
                else:
                    cal_rows.append(row)

    actuals = pd.DataFrame(actual_rows).drop_duplicates(subset=["series_id", "date"])
    return pd.DataFrame(cal_rows), pd.DataFrame(eval_rows), actuals, actuals


def _coverage_80(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> float:
    merged = forecasts.merge(actuals, on=["series_id", "date"], how="inner")
    y = merged["sales"].to_numpy()
    return float(np.mean((y >= merged["q10"].to_numpy()) & (y <= merged["q90"].to_numpy())))


def test_conformal_widens_narrow_intervals() -> None:
    cal_df, eval_df, actuals, _ = _make_cal_eval_data(half_width=5.0, seed=11)
    raw_cov = _coverage_80(eval_df, actuals)
    assert raw_cov < 0.50

    calibrator = ConformalCalibrator().fit(cal_df, actuals, target_coverage=0.80)
    calibrated = calibrator.calibrate(eval_df, actuals)
    validate_forecast_frame(calibrated)

    cal_cov = _coverage_80(calibrated, actuals)
    assert 0.75 <= cal_cov <= 0.85


def test_conformal_narrows_wide_intervals() -> None:
    cal_df, eval_df, actuals, _ = _make_cal_eval_data(half_width=30.0, seed=22)
    raw_cov = _coverage_80(eval_df, actuals)
    assert raw_cov > 0.95

    calibrator = ConformalCalibrator().fit(cal_df, actuals, target_coverage=0.80)
    calibrated = calibrator.calibrate(eval_df, actuals)
    validate_forecast_frame(calibrated)

    cal_cov = _coverage_80(calibrated, actuals)
    assert 0.75 <= cal_cov <= 0.85


def test_conformal_save_load_and_unseen_family_fallback(tmp_path: Path) -> None:
    cal_df, eval_df, actuals, _ = _make_cal_eval_data(half_width=5.0, seed=33)
    calibrator = ConformalCalibrator().fit(cal_df, actuals, target_coverage=0.80)
    preds_before = calibrator.calibrate(eval_df, actuals)

    save_dir = tmp_path / "cal_model"
    calibrator.save(str(save_dir))
    assert (save_dir / CALIBRATOR_FILENAME).exists()

    loaded = ConformalCalibrator.load(str(save_dir))
    preds_after = loaded.calibrate(eval_df, actuals)
    pd.testing.assert_frame_equal(preds_before, preds_after)

    # Unseen family falls back to global_deltas
    unseen_df = eval_df.iloc[:28].copy()
    unseen_df["series_id"] = "99__UNSEEN_FAMILY"
    unseen_cal = loaded.calibrate(unseen_df)
    validate_forecast_frame(unseen_cal)
