"""Tests for TimesFMForecaster (A1.4)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contracts.forecasting import Forecaster, validate_forecast_frame
from src.forecasting import build_forecaster, load_forecaster
from src.forecasting.timesfm_forecaster import TimesFMForecaster


def _make_synthetic_panel(n_series: int = 4, n_days: int = 60) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(7)
    rows = []
    for s_idx in range(n_series):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(n_days):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + timedelta(days=d_idx),
                    "sales": float(60.0 + 12.0 * np.sin(d_idx / 7.0) + rng.normal(0, 2.0)),
                }
            )
    return pd.DataFrame(rows)


def test_factory_and_save_load_roundtrip(tmp_path: Path) -> None:
    model = build_forecaster("timesfm", batch_size=16)
    assert isinstance(model, TimesFMForecaster)
    assert isinstance(model, Forecaster)
    assert model.name == "timesfm"
    assert model.fit(pd.DataFrame(), date(2017, 2, 1)) is model

    save_dir = tmp_path / "timesfm_model"
    model.save(str(save_dir))
    loaded = load_forecaster(str(save_dir))
    assert isinstance(loaded, TimesFMForecaster)
    assert loaded.batch_size == 16
    assert loaded.repo_id == "google/timesfm-2.5-200m-pytorch"


@pytest.mark.ml
def test_timesfm_predict_valid_and_no_leakage() -> None:
    panel = _make_synthetic_panel(n_series=4, n_days=60)
    cutoff = date(2017, 2, 10)

    model = TimesFMForecaster(batch_size=2)
    preds = model.predict(panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 4 * 28

    mutated = panel.copy()
    mutated.loc[pd.to_datetime(mutated["date"]) > pd.Timestamp(cutoff), "sales"] = 99999.0
    preds_mutated = model.predict(mutated, cutoff=cutoff, horizon=28)
    pd.testing.assert_frame_equal(preds, preds_mutated)
