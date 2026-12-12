"""Tests for A5.1 panel/v2 ablation C5 error publishing."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_adapter_ablation import run_adapter_ablation_publish
from src.contracts.errors import validate_errors_frame
from src.contracts.panel import SIGNAL_SOURCES


def _seed_panel_v2_and_base(root: Path, cutoffs: list[date], n_days: int = 120) -> None:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(31)
    rows = []
    for s_idx, fam in ((1, "GROCERY I"), (2, "BEVERAGES")):
        sid = f"{s_idx}__{fam}"
        for d_idx in range(n_days):
            cur = start + timedelta(days=d_idx)
            promo = int(d_idx % 5 == 0)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "store_nbr": s_idx,
                    "family": fam,
                    "store_type": "A",
                    "city": "Quito",
                    "state": "Pichincha",
                    "cluster": 1,
                    "sales": float(100.0 + 15.0 * promo + rng.normal(0, 2.0)),
                    "onpromotion": promo,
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
    panel_dir = root / "processed" / "panel" / "v2"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(panel_dir / "panel.parquet", index=False)

    m_dir = root / "experiments" / "p1_backtest" / "forecasts" / "timesfm"
    m_dir.mkdir(parents=True, exist_ok=True)
    for c_date in cutoffs:
        fc_rows = []
        for s_idx, fam in ((1, "GROCERY I"), (2, "BEVERAGES")):
            sid = f"{s_idx}__{fam}"
            for step in range(1, 29):
                fc_rows.append(
                    {
                        "series_id": sid,
                        "cutoff": c_date,
                        "date": c_date + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": "timesfm",
                        "model_version": "timesfm-zs",
                        "q10": 90.0,
                        "q50": 100.0,
                        "q90": 110.0,
                        "mean": 100.0,
                    }
                )
        pd.DataFrame(fc_rows).to_parquet(m_dir / f"{c_date.isoformat()}.parquet", index=False)


def test_run_adapter_ablation_publishes_valid_c5_parquets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    cutoffs = [date(2017, 2, 15), date(2017, 3, 15)]
    _seed_panel_v2_and_base(tmp_path, cutoffs=cutoffs)

    paths = run_adapter_ablation_publish(
        panel_version="v2",
        cutoffs=cutoffs,
        study="p5",
        base_model="timesfm",
        max_series=2,
    )

    assert len(paths) == (1 + len(SIGNAL_SOURCES)) * len(cutoffs)
    for p in paths[:3]:
        assert p.exists()
        validate_errors_frame(pd.read_parquet(p))


def test_run_adapter_ablation_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_adapter_ablation.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_adapter_ablation.py', run_name='__main__')\n"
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
