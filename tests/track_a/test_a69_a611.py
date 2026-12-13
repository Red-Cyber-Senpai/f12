"""Offline tests for A6.9 Walmart publishing and A6.11 final holdout report."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from scripts.track_a.run_a611_final_holdout import run_a611_final_holdout
from scripts.track_a.run_a69_walmart_publish import run_a69_walmart_publish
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


def test_a69_walmart_publish_and_a611_final_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures_wm = Path("tests/fixtures/processed/panel/walmart/v1/panel.parquet")
    dest_wm = tmp_path / "processed" / "panel" / "walmart" / "v1" / "panel.parquet"
    dest_wm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fixtures_wm, dest_wm)

    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    res = run_a69_walmart_publish(
        model_name="lgbm_quantile",
        cutoff=date(2012, 7, 27),
        horizon=13,
        run_id="wm-test-01",
        max_series=3,
    )
    assert res["run_id"] == "wm-test-01"

    ptr = LatestPointer.from_dict(
        json.loads((tmp_path / "predictions" / "walmart" / "LATEST.json").read_text(encoding="utf-8"))
    )
    validate_latest_pointer(ptr)

    fc = pd.read_parquet(tmp_path / "predictions" / "walmart" / "wm-test-01" / "forecasts.parquet")
    validate_forecast_frame(fc)

    err = pd.read_parquet(tmp_path / "monitoring" / "errors" / "walmart" / "2012-07-27.parquet")
    validate_errors_frame(err)

    local_exp = pd.read_parquet(tmp_path / "explanations" / "walmart" / "wm-test-01" / "local.parquet")
    validate_local_explanations(local_exp, forecasts=fc)
    global_exp = json.loads(
        (tmp_path / "explanations" / "walmart" / "wm-test-01" / "global.json").read_text(encoding="utf-8")
    )
    validate_global_explanations(global_exp)

    out_csv = tmp_path / "p6_final_holdout.csv"
    df = run_a611_final_holdout(output_csv=out_csv)
    assert out_csv.exists()
    assert list(df.columns) == [
        "dataset_id",
        "model",
        "cutoff",
        "wql",
        "wape",
        "mae",
        "rmse",
        "coverage_80",
        "wmae",
    ]
    assert "walmart" in df["dataset_id"].tolist()
    assert df.loc[df["dataset_id"] == "walmart", "wmae"].notna().all()

    # Regression: Walmart panel with is_holiday and NO weight column
    wm_no_wt = pd.read_parquet(dest_wm).drop(columns=["weight"], errors="ignore")
    wm_no_wt.to_parquet(dest_wm, index=False)
    df2 = run_a611_final_holdout(output_csv=out_csv)
    assert df2.loc[df2["dataset_id"] == "walmart", "wmae"].notna().all()


def test_a69_a611_cli_help_no_torch() -> None:
    for script in ("scripts/track_a/run_a69_walmart_publish.py", "scripts/track_a/run_a611_final_holdout.py"):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, runpy\n"
                    f"sys.argv = ['{script}', '--help']\n"
                    "try:\n"
                    f"    runpy.run_path('{script}', run_name='__main__')\n"
                    "except SystemExit as e:\n"
                    "    assert e.code == 0\n"
                    "assert 'torch' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} stderr: {proc.stderr}"
