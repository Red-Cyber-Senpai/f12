"""Tests for batch forecast CLI (A1.5 / C3)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_batch_forecast import run_batch_forecast
from src.contracts.forecasting import (
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)


def _write_synthetic_panel(root: Path, n_series: int = 2, n_days: int = 90) -> None:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(55)
    rows = []
    for s_idx in range(n_series):
        store_nbr = s_idx + 1
        family = "GROCERY I" if s_idx % 2 == 0 else "BEVERAGES"
        sid = f"{store_nbr}__{family}"
        for d_idx in range(n_days):
            cur = start + timedelta(days=d_idx)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "store_nbr": store_nbr,
                    "family": family,
                    "store_type": "A",
                    "city": "Quito",
                    "state": "Pichincha",
                    "cluster": 1,
                    "sales": float(80.0 + 10.0 * np.sin(d_idx / 7.0) + rng.normal(0, 2.0)),
                    "onpromotion": int(d_idx % 5 == 0),
                    "is_holiday_national": 0,
                    "is_holiday_regional": 0,
                    "is_holiday_local": 0,
                    "is_workday": 1,
                    "is_payday": int(cur.day == 15),
                    "event_flag": 0,
                    "oil_price": 50.0,
                    "transactions": 1000.0,
                    "temp_max_c": 22.0,
                    "precip_mm": 0.0,
                    "search_index": 50.0,
                    "is_closed": 0,
                }
            )
    panel_dir = root / "processed" / "panel" / "v1"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(panel_dir / "panel.parquet", index=False)


def test_batch_forecast_end_to_end_lgbm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    _write_synthetic_panel(tmp_path)

    cutoff = date(2017, 3, 1)
    forecasts, pointer = run_batch_forecast(
        model_spec="lgbm_quantile",
        cutoff=cutoff,
        panel_version="v1",
        horizon=28,
        fit_if_needed=True,
        update_latest=True,
        run_id="test-run-01",
    )
    validate_forecast_frame(forecasts)
    validate_latest_pointer(pointer)

    pq_path = tmp_path / "predictions" / "test-run-01" / "forecasts.parquet"
    assert pq_path.exists()
    loaded_pq = pd.read_parquet(pq_path)
    validate_forecast_frame(loaded_pq)

    latest_path = tmp_path / "predictions" / "LATEST.json"
    assert latest_path.exists()
    loaded_ptr = LatestPointer.from_dict(json.loads(latest_path.read_text(encoding="utf-8")))
    validate_latest_pointer(loaded_ptr)
    assert loaded_ptr.run_id == "test-run-01"


def test_batch_forecast_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_batch_forecast.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_batch_forecast.py', run_name='__main__')\n"
                "except SystemExit as e:\n"
                "    assert e.code == 0\n"
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_offline_b11_fixture_with_lgbm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)

    from src.common.storage import resolve
    from src.forecasting.features import build_direct_features
    from src.forecasting.lgbm_quantile_forecaster import LGBMQuantileForecaster

    panel_path = resolve("f12://processed/panel/v1/panel.parquet")
    assert panel_path.exists()
    panel = pd.read_parquet(panel_path)

    max_date = pd.to_datetime(panel["date"]).max().date()
    cutoff = max_date - timedelta(days=28)

    feats = build_direct_features(panel, cutoff=cutoff, horizon=28)
    assert not feats.empty

    model = LGBMQuantileForecaster(n_estimators=10).fit(panel, train_end=cutoff)
    preds = model.predict(panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
