"""Tests for Phase 2 experiment runner (A2.1/A2.3/A2.4)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_p2_experiments import run_p2_experiments
from src.forecasting.conformal_calibrator import ConformalCalibrator
from src.forecasting.ensemble_router import EnsembleRouter


def _write_synthetic_panel_and_p1_cache(
    root: Path, cutoffs: list[date], n_days: int = 160
) -> None:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(77)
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
                    "sales": float(100.0 + 20.0 * promo + rng.normal(0, 2.0)),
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
    panel_dir = root / "processed" / "panel" / "v1"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(panel_dir / "panel.parquet", index=False)

    cache_root = root / "experiments" / "p1_backtest" / "forecasts"
    for m_name, bias in (("timesfm", 0.0), ("chronos_bolt", 2.0), ("lgbm_quantile", -2.0)):
        m_dir = cache_root / m_name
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
                            "model_name": m_name,
                            "model_version": f"{m_name}-v1",
                            "q10": 90.0 + bias,
                            "q50": 100.0 + bias,
                            "q90": 110.0 + bias,
                            "mean": 100.0 + bias,
                        }
                    )
            pd.DataFrame(fc_rows).to_parquet(m_dir / f"{c_date.isoformat()}.parquet", index=False)


def test_p2_experiments_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    cutoffs = [date(2017, 2, 15), date(2017, 3, 15), date(2017, 4, 15)]
    _write_synthetic_panel_and_p1_cache(tmp_path, cutoffs=cutoffs)

    out_dir = tmp_path / "out"
    summary = run_p2_experiments(
        panel_version="v1",
        cutoffs=cutoffs,
        output_dir=out_dir,
    )

    assert (out_dir / "p2_backtest.csv").exists()
    assert (out_dir / "p2_adapter_ablation.csv").exists()
    assert not summary.empty
    for col in ("wql", "mae", "coverage_80"):
        assert col in summary.columns
        assert np.isfinite(summary[col]).all()

    ens_dir = tmp_path / "models" / "ensemble" / "ensemble-v1"
    loaded_router = EnsembleRouter.load(str(ens_dir))
    assert isinstance(loaded_router, EnsembleRouter)
    loaded_cal = ConformalCalibrator.load(str(ens_dir))
    assert isinstance(loaded_cal, ConformalCalibrator)


def test_p2_experiments_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_p2_experiments.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_p2_experiments.py', run_name='__main__')\n"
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
