"""Tests for Phase 1 rolling-origin backtest runner (A1.6)."""

from __future__ import annotations

import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_p1_backtest import run_p1_backtest
from src.common import storage
from src.contracts.forecasting import validate_forecast_frame


def test_p1_backtest_end_to_end_offline_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)

    panel_path = storage.resolve("f12://processed/panel/v1/panel.parquet")
    panel = pd.read_parquet(panel_path)
    max_date = pd.to_datetime(panel["date"]).max().date()
    cutoff = max_date - timedelta(days=28)

    cache_dir = tmp_path / "cache"
    out_csv = tmp_path / "p1_backtest.csv"

    summary = run_p1_backtest(
        models=["lgbm_quantile"],
        panel_version="v1",
        cutoffs=[cutoff],
        horizon=28,
        cache_dir=str(cache_dir),
        output_csv=out_csv,
        skip_existing=False,
    )

    cached_pq = cache_dir / "lgbm_quantile" / f"{cutoff.isoformat()}.parquet"
    assert cached_pq.exists()
    validate_forecast_frame(pd.read_parquet(cached_pq))

    assert out_csv.exists()
    assert not summary.empty
    for col in ("wql", "mae", "coverage_80"):
        assert col in summary.columns
        assert np.isfinite(summary[col]).all()

    # Re-run with skip_existing=True and verify cached parquet mtime is unchanged
    mtime_before = cached_pq.stat().st_mtime
    summary2 = run_p1_backtest(
        models=["lgbm_quantile"],
        panel_version="v1",
        cutoffs=[cutoff],
        horizon=28,
        cache_dir=str(cache_dir),
        output_csv=out_csv,
        skip_existing=True,
    )
    assert cached_pq.stat().st_mtime == mtime_before
    pd.testing.assert_frame_equal(summary, summary2)


def test_p1_backtest_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_p1_backtest.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_p1_backtest.py', run_name='__main__')\n"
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


def test_parse_cutoffs_ext() -> None:
    from scripts.track_a.run_p1_backtest import _parse_cutoffs
    from src.contracts.panel import BACKTEST_CUTOFFS_EXT

    assert _parse_cutoffs(None) is None
    ext = _parse_cutoffs("ext")
    assert ext == list(BACKTEST_CUTOFFS_EXT)
    assert len(ext) == 12
    assert _parse_cutoffs("2017-01-31,2017-02-28") == [
        pd.Timestamp("2017-01-31").date(),
        pd.Timestamp("2017-02-28").date(),
    ]
