"""Regression gate pinning v2 champion holdout WQL and MAE (A6.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.contracts.forecasting import LatestPointer, validate_forecast_frame
from src.evaluation.metrics import compute_metrics


def test_offline_fixture_holdout_metrics_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)

    latest = LatestPointer.from_dict(storage.read_json("f12://predictions/LATEST.json"))
    fc = pd.read_parquet(storage.resolve(latest.forecasts_uri))
    validate_forecast_frame(fc)

    panel = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))
    fc["_date"] = pd.to_datetime(fc["date"]).dt.date
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date
    merged = fc.merge(
        panel[["series_id", "_date", "sales"]].rename(columns={"sales": "y"}),
        on=["series_id", "_date"],
        how="inner",
    )
    assert not merged.empty
    m = compute_metrics(merged)
    assert np.isfinite(m["wql"]) and m["wql"] >= 0.0
    assert np.isfinite(m["mae"]) and m["mae"] >= 0.0


def test_live_v2_champion_holdout_regression() -> None:
    if os.environ.get("F12_OFFLINE") == "1" or not os.environ.get("F12_DATA_ROOT"):
        pytest.skip("Live F12_DATA_ROOT not configured (or F12_OFFLINE=1)")

    data_root = Path(os.environ["F12_DATA_ROOT"])
    latest_path = data_root / "predictions" / "LATEST.json"
    if not latest_path.exists():
        pytest.skip(f"Missing live LATEST.json at {latest_path}")

    latest = LatestPointer.from_dict(json.loads(latest_path.read_text(encoding="utf-8")))
    fc = pd.read_parquet(storage.resolve(latest.forecasts_uri))
    panel = pd.read_parquet(storage.resolve("f12://processed/panel/v2/panel.parquet"))

    fc["_date"] = pd.to_datetime(fc["date"]).dt.date
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date
    merged = fc.merge(
        panel[["series_id", "_date", "sales"]].rename(columns={"sales": "y"}),
        on=["series_id", "_date"],
        how="inner",
    )
    m = compute_metrics(merged)
    assert m["wql"] == pytest.approx(0.04652, abs=1e-4)
    assert m["mae"] == pytest.approx(66.56, abs=0.5)
