"""Tests for closed-day masking and D2 holiday-distance features (A6.2)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.contracts.forecasting import validate_forecast_frame
from src.forecasting.features import build_direct_features
from src.forecasting.postprocess import apply_closed_days


def test_apply_closed_days_zeros_closed_rows_only() -> None:
    cutoff = date(2017, 12, 20)
    dates = [cutoff + timedelta(days=s) for s in range(1, 8)]
    panel = pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"] * 7,
            "date": dates,
            "is_closed_future": [1 if d == date(2017, 12, 25) else 0 for d in dates],
        }
    )
    fc = pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"] * 7,
            "cutoff": [cutoff] * 7,
            "date": dates,
            "horizon_step": list(range(1, 8)),
            "model_name": ["lgbm_quantile"] * 7,
            "model_version": ["v1"] * 7,
            "q10": [80.0] * 7,
            "q50": [100.0] * 7,
            "q90": [120.0] * 7,
            "mean": [100.0] * 7,
        }
    )

    masked = apply_closed_days(fc, panel)
    validate_forecast_frame(masked)

    xmas = masked[masked["date"] == date(2017, 12, 25)]
    assert (xmas[["q10", "q50", "q90", "mean"]] == 0.0).all().all()

    open_days = masked[masked["date"] != date(2017, 12, 25)]
    assert (open_days["q50"] == 100.0).all()


def test_d2_holiday_distance_features_included_when_present() -> None:
    start = date(2017, 1, 1)
    rows = []
    for d_idx in range(40):
        cur = start + timedelta(days=d_idx)
        rows.append(
            {
                "series_id": "1__GROCERY I",
                "date": cur,
                "sales": 100.0,
                "is_closed_future": 0,
                "days_to_holiday": 3,
                "days_since_holiday": 5,
                "holiday_window": 1,
                "is_dec24": 0,
                "is_dec31": 0,
            }
        )
    panel = pd.DataFrame(rows)
    feats = build_direct_features(panel, cutoff=date(2017, 1, 10), horizon=7)
    for col in (
        "is_closed_future",
        "days_to_holiday",
        "days_since_holiday",
        "holiday_window",
        "is_dec24",
        "is_dec31",
    ):
        assert col in feats.columns
