"""Tests for B6.6 dataset-spec-driven metrics (WMAE, MASE), masking, and Favorita parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.contracts.dataset import get_spec
from src.evaluation.masking import mask_future
from src.evaluation.metrics import compute_mase, compute_metrics, compute_wmae


def test_wmae_5x_holiday_and_mase_seasonal() -> None:
    y = np.array([100.0, 200.0])
    yhat = np.array([90.0, 180.0])  # errors: 10, 20
    weights = np.array([1.0, 5.0])  # (1*10 + 5*20) / 6 = 110 / 6
    assert compute_wmae(y, yhat, weights) == pytest.approx(110.0 / 6.0)
    assert compute_wmae(y, yhat) == pytest.approx(15.0)

    # MASE with season_length=52
    y_train = np.arange(1, 60, dtype=np.float64)
    # seasonal diff is 52 everywhere -> scale = 52.0; mae = 15.0 -> mase = 15 / 52
    assert compute_mase(y, yhat, y_train, season_length=52) == pytest.approx(15.0 / 52.0)


def test_walmart_mask_future_blocks_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    spec = get_spec("walmart")
    w_panel = pd.read_parquet(storage.resolve("f12://processed/panel/walmart/v1/panel.parquet"))

    masked = mask_future(w_panel, spec.holdout_cutoff, spec=spec)
    post = masked[pd.to_datetime(masked["date"]).dt.date > spec.holdout_cutoff]
    assert not post.empty
    assert post["sales"].isna().all()
    for col in spec.past_observed_cols:
        assert post[col].isna().all()
    # known_future_cols remain intact
    assert post["is_holiday"].notna().all()


def test_favorita_metrics_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    df = pd.read_parquet(storage.resolve("f12://monitoring/errors/2017-07-18.parquet"))
    m = compute_metrics(df)
    assert m["wql"] == pytest.approx(
        float(df["pinball_mean"].astype("float64").sum() / df["abs_y"].astype("float64").sum()),
        abs=1e-7,
    )
    assert m["mae"] == pytest.approx(float(df["ae"].astype("float64").mean()), abs=1e-7)
