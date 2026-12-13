"""Offline tests for Walmart weekly backtest runner (A6.8)."""

from __future__ import annotations

import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_walmart_backtest import run_walmart_backtest
from src.common import storage
from src.contracts.forecasting import validate_forecast_frame


def test_walmart_backtest_offline_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)

    panel_path = storage.resolve("f12://processed/panel/walmart/v1/panel.parquet")
    panel = pd.read_parquet(panel_path)
    max_date = pd.to_datetime(panel["date"]).max().date()
    cutoff = max_date - timedelta(weeks=13)

    cache_dir = tmp_path / "wm_cache"
    out_csv = tmp_path / "p6_walmart_backtest.csv"

    summary = run_walmart_backtest(
        models=["seasonal_naive", "lgbm_quantile"],
        cutoffs=[cutoff],
        horizon=13,
        max_series=3,
        cache_dir=str(cache_dir),
        output_csv=out_csv,
    )

    assert out_csv.exists()
    assert not summary.empty
    assert "wmae" in summary.columns
    for col in ("wmae", "wql", "wape", "mae", "coverage_80"):
        assert col in summary.columns
        assert np.isfinite(summary[col]).all()

    for m_name in ("seasonal_naive", "lgbm_quantile"):
        pq = cache_dir / m_name / f"{cutoff.isoformat()}.parquet"
        assert pq.exists()
        fc = pd.read_parquet(pq)
        validate_forecast_frame(fc)
        assert fc["horizon_step"].max() == 13
        # Weekly W-FRI dates (day_of_week == 4)
        assert (pd.to_datetime(fc["date"]).dt.day_of_week == 4).all()


def test_walmart_backtest_reads_yaml_cutoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)

    summary = run_walmart_backtest(
        models=["seasonal_naive"],
        cutoffs=None,
        max_series=2,
        cache_dir=str(tmp_path / "wm_yaml_cache"),
        output_csv=tmp_path / "wm_yaml.csv",
    )
    assert not summary.empty
    assert "wmae" in summary.columns


def test_walmart_backtest_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_walmart_backtest.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_walmart_backtest.py', run_name='__main__')\n"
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
