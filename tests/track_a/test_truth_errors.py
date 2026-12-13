"""Tests for A6.1 truth error publishing and generalization gap CSV."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.publish_truth_errors import publish_truth_errors
from src.contracts.errors import validate_errors_frame


def test_publish_truth_errors_offline_and_gap_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    start = date(2017, 1, 1)
    rng = np.random.default_rng(7)
    rows = []
    for s_idx, fam in ((1, "GROCERY I"), (2, "BEVERAGES")):
        sid = f"{s_idx}__{fam}"
        for d_idx in range(120):
            cur = start + timedelta(days=d_idx)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "store_nbr": s_idx,
                    "family": fam,
                    "sales": float(100.0 + rng.normal(0, 2.0)),
                }
            )
    panel_dir = tmp_path / "processed" / "panel" / "v2"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(panel_dir / "panel.parquet", index=False)

    cutoffs = [date(2017, 2, 15), date(2017, 3, 15)]
    out_csv = tmp_path / "p6_generalization_gap.csv"

    gap_df = publish_truth_errors(
        panel_version="v2",
        cutoffs=cutoffs,
        max_series=2,
        output_csv=out_csv,
    )

    assert out_csv.exists()
    assert not gap_df.empty
    assert "seasonal_naive" in gap_df["model"].tolist()
    assert {"fit_wql", "oos_wql", "relative_gap"}.issubset(gap_df.columns)

    for c_date in cutoffs:
        pq = tmp_path / "experiments" / "truth" / "seasonal_naive" / f"errors_{c_date.isoformat()}.parquet"
        assert pq.exists()
        validate_errors_frame(pd.read_parquet(pq))


def test_publish_truth_errors_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['publish_truth_errors.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/publish_truth_errors.py', run_name='__main__')\n"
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
