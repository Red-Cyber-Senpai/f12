"""Tests for A3.4 holdout evaluation and artifact publishing."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_a34_publish import run_a34_publish
from src.contracts.errors import validate_errors_frame
from src.contracts.explain import (
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import (
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.registry.registry import get_champion


def _seed_panel_and_base_fms(root: Path, cutoff: date, n_days: int = 120) -> None:
    start = cutoff - timedelta(days=n_days - 29)
    rng = np.random.default_rng(123)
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
    panel_dir = root / "processed" / "panel" / "v1"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(panel_dir / "panel.parquet", index=False)

    base_root = root / "experiments" / "a34_holdout" / "base_forecasts"
    for m_name, bias in (("timesfm", 0.0), ("chronos_bolt", 2.0)):
        m_dir = base_root / m_name
        m_dir.mkdir(parents=True, exist_ok=True)
        fc_rows = []
        for s_idx, fam in ((1, "GROCERY I"), (2, "BEVERAGES")):
            sid = f"{s_idx}__{fam}"
            for step in range(1, 29):
                fc_rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": m_name,
                        "model_version": f"{m_name}-v1",
                        "q10": 90.0 + bias,
                        "q50": 100.0 + bias,
                        "q90": 110.0 + bias,
                        "mean": 100.0 + bias,
                    }
                )
        pd.DataFrame(fc_rows).to_parquet(m_dir / f"{cutoff.isoformat()}.parquet", index=False)


def test_a34_publish_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    cutoff = date(2017, 7, 18)
    run_id = "20170718T0000-champion"
    _seed_panel_and_base_fms(tmp_path, cutoff=cutoff)

    out_csv = tmp_path / "a34_holdout.csv"
    df = run_a34_publish(
        panel_version="v1",
        cutoff=cutoff,
        horizon=28,
        run_id=run_id,
        model_version="ensemble-v1",
        stage="publish",
        output_csv=out_csv,
    )
    assert out_csv.exists()
    assert len(df) == 5

    fc = pd.read_parquet(tmp_path / "predictions" / run_id / "forecasts.parquet")
    validate_forecast_frame(fc)

    ptr = LatestPointer.from_dict(
        json.loads((tmp_path / "predictions" / "LATEST.json").read_text(encoding="utf-8"))
    )
    validate_latest_pointer(ptr)
    assert ptr.explanations_uri == f"f12://explanations/{run_id}/"

    err = pd.read_parquet(tmp_path / "monitoring" / "errors" / f"{cutoff.isoformat()}.parquet")
    validate_errors_frame(err)

    local_exp = pd.read_parquet(tmp_path / "explanations" / run_id / "local.parquet")
    validate_local_explanations(local_exp, forecasts=fc)
    global_exp = json.loads(
        (tmp_path / "explanations" / run_id / "global.json").read_text(encoding="utf-8")
    )
    validate_global_explanations(global_exp)

    assert get_champion().version == "ensemble-v1"


def test_a34_publish_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_a34_publish.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_a34_publish.py', run_name='__main__')\n"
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
