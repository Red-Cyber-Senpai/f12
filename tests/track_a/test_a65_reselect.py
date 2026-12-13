"""Offline tests for A6.5 champion re-selection on panel/v3."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_a65_champion_reselect import (
    run_a65_champion_reselect,
    select_winning_candidate,
)


def test_select_winning_candidate_enforces_coverage_band() -> None:
    df = pd.DataFrame(
        [
            {"model": "too_narrow", "row_type": "overall", "wql": 0.02, "coverage_80": 0.55},
            {"model": "in_band_best", "row_type": "overall", "wql": 0.04, "coverage_80": 0.80},
            {"model": "in_band_worse", "row_type": "overall", "wql": 0.06, "coverage_80": 0.78},
        ]
    )
    assert select_winning_candidate(df) == "in_band_best"


def test_a65_reselect_offline_with_closed_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    start = date(2017, 1, 1)
    rng = np.random.default_rng(19)
    rows = []
    for s_idx, fam in ((1, "GROCERY I"), (2, "BEVERAGES")):
        sid = f"{s_idx}__{fam}"
        for d_idx in range(120):
            cur = start + timedelta(days=d_idx)
            closed = int(d_idx % 30 == 0)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "sales": 0.0 if closed else float(100.0 + rng.normal(0, 3.0)),
                    "is_closed_future": closed,
                }
            )
    panel_dir = tmp_path / "processed" / "panel" / "favorita" / "v3"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(panel_dir / "panel.parquet", index=False)

    cutoffs = [date(2017, 2, 15), date(2017, 3, 15)]
    for m_name, sub, hw in (
        ("timesfm", "experiments/p1_backtest/forecasts/timesfm", 10.0),
        ("timesfm+adapter", "experiments/p2_backtest/forecasts/timesfm_adapted", 5.0),
    ):
        mdir = tmp_path / sub
        mdir.mkdir(parents=True, exist_ok=True)
        for c_date in cutoffs:
            fc_rows = []
            for sid in ("1__GROCERY I", "2__BEVERAGES"):
                for step in range(1, 29):
                    fc_rows.append(
                        {
                            "series_id": sid,
                            "cutoff": c_date,
                            "date": c_date + timedelta(days=step),
                            "horizon_step": step,
                            "model_name": m_name,
                            "model_version": f"{m_name}-1",
                            "q10": 100.0 - hw,
                            "q50": 100.0,
                            "q90": 100.0 + hw,
                            "mean": 100.0,
                        }
                    )
            pd.DataFrame(fc_rows).to_parquet(mdir / f"{c_date.isoformat()}.parquet", index=False)

    out_csv = tmp_path / "p6_champion_reselect.csv"
    summary_df, winner = run_a65_champion_reselect(
        panel_version="v3",
        cutoffs=cutoffs,
        output_csv=out_csv,
    )
    assert out_csv.exists()
    assert not summary_df.empty
    assert winner in summary_df["model"].unique()


def test_a65_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_a65_champion_reselect.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_a65_champion_reselect.py', run_name='__main__')\n"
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
