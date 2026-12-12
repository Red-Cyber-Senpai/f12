"""Tests for batch explanation publishing CLI (A3.3 / C7)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_a.run_batch_explain import run_batch_explain
from src.contracts.explain import (
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import LatestPointer, validate_latest_pointer
from src.forecasting.lgbm_quantile_forecaster import LGBMQuantileForecaster


def _write_synthetic_panel(root: Path, n_series: int = 2, n_days: int = 90) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(88)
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
    df = pd.DataFrame(rows)
    panel_dir = root / "processed" / "panel" / "v1"
    panel_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(panel_dir / "panel.parquet", index=False)
    return df


def test_batch_explain_end_to_end_lgbm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    panel = _write_synthetic_panel(tmp_path)
    cutoff = date(2017, 3, 1)

    model = LGBMQuantileForecaster(n_estimators=15, version="lgbm-test-v1").fit(
        panel, train_end=cutoff
    )
    model_dir = tmp_path / "models" / "lgbm-test-v1"
    model.save(str(model_dir))

    forecasts = model.predict(panel, cutoff=cutoff, horizon=28)
    run_id = "test-explain-01"
    fc_dir = tmp_path / "predictions" / run_id
    fc_dir.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(fc_dir / "forecasts.parquet", index=False)

    ptr = LatestPointer(
        run_id=run_id,
        model_version="lgbm-test-v1",
        cutoff=cutoff.isoformat(),
        horizon=28,
        created_at="2017-03-01T00:00:00Z",
        forecasts_uri=f"f12://predictions/{run_id}/forecasts.parquet",
        explanations_uri=None,
    )
    (tmp_path / "predictions" / "LATEST.json").write_text(
        json.dumps(ptr.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    local_df, global_dict = run_batch_explain(
        run_id=run_id,
        model_spec=str(model_dir),
        cutoff=cutoff,
        panel_version="v1",
    )
    validate_local_explanations(local_df, forecasts=forecasts)
    validate_global_explanations(global_dict)

    local_pq = tmp_path / "explanations" / run_id / "local.parquet"
    global_json = tmp_path / "explanations" / run_id / "global.json"
    assert local_pq.exists()
    assert global_json.exists()

    updated_ptr = LatestPointer.from_dict(
        json.loads((tmp_path / "predictions" / "LATEST.json").read_text(encoding="utf-8"))
    )
    validate_latest_pointer(updated_ptr)
    assert updated_ptr.explanations_uri == f"f12://explanations/{run_id}/"


def test_batch_explain_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_batch_explain.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_batch_explain.py', run_name='__main__')\n"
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
