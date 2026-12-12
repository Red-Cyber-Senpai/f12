"""Tests for unified WQL, WAPE, sMAPE, and C5 v2 error columns (B4.1)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.contracts.errors import ERROR_V2_COLUMNS, validate_errors_frame
from src.evaluation.errors import score_forecasts
from src.evaluation.metrics import compute_metrics, smape, wape, weighted_quantile_loss


def test_wape_and_smape_with_zero_sales() -> None:
    y = np.array([0.0, 10.0, 20.0])
    yhat = np.array([0.0, 12.0, 18.0])
    # WAPE: (0 + 2 + 2) / (0 + 10 + 20) = 4 / 30
    assert wape(y, yhat) == pytest.approx(4.0 / 30.0)
    # sMAPE: mean([0, 2*2/22, 2*2/38])
    expected_smape = np.mean([0.0, 4.0 / 22.0, 4.0 / 38.0])
    assert smape(y, yhat) == pytest.approx(expected_smape)

    zeros = np.array([0.0, 0.0])
    assert wape(zeros, zeros) == pytest.approx(0.0)
    assert smape(zeros, zeros) == pytest.approx(0.0)


def test_score_forecasts_populates_c5_v2_and_matches_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")

    latest = storage.read_json("f12://predictions/LATEST.json")
    forecasts_df = pd.read_parquet(storage.resolve(latest["forecasts_uri"]))
    panel_df = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))

    errors_df, summary = score_forecasts(forecasts_df, panel_df)
    validate_errors_frame(errors_df)
    for col in ERROR_V2_COLUMNS:
        assert col in errors_df.columns

    direct_wql = weighted_quantile_loss(
        errors_df["y"], errors_df["q10"], errors_df["q50"], errors_df["q90"]
    )
    assert summary["overall"]["wql"] == pytest.approx(direct_wql, abs=1e-6)
    assert "wape" in summary["overall"]
    assert "smape" in summary["overall"]


def test_canonical_wql_regression() -> None:
    data_root = os.environ.get("F12_DATA_ROOT")
    if data_root:
        live_path = Path(data_root) / "monitoring" / "errors" / "2017-07-18.parquet"
        if live_path.exists():
            df = pd.read_parquet(live_path)
            m = compute_metrics(df)
            assert m["wql"] == pytest.approx(0.046525, abs=1e-4)
            assert m["coverage_80"] == pytest.approx(0.801248, abs=1e-4)
            return

    # Offline fallback
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "monitoring" / "errors" / "2017-07-18.parquet"
    df = pd.read_parquet(fixture_path)
    m = compute_metrics(df)
    assert 0.0 <= m["wql"] < 1.0
    assert 0.0 <= m["coverage_80"] <= 1.0
