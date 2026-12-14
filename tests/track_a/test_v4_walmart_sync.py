"""Tests for A7.2 Walmart artifact sync and dataset-aware ablation."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from scripts.track_a.run_adapter_ablation import run_adapter_ablation_publish
from scripts.track_a.sync_v4_walmart_artifacts import sync_all
from src.contracts.pipeline import validate_pipeline_manifest
from src.contracts.registry import validate_registry
from src.registry.registry import load_registry


def test_sync_v4_walmart_artifacts_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures_wm = Path("tests/fixtures/processed/panel/walmart/v1/panel.parquet")
    dest_wm = tmp_path / "processed" / "panel" / "walmart" / "v1" / "panel.parquet"
    dest_wm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fixtures_wm, dest_wm)

    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    df = sync_all(max_series=2)
    assert list(df.columns) == [
        "dropped_source",
        "delta_wql",
        "delta_wql_ci_low",
        "delta_wql_ci_high",
        "delta_wmae",
        "delta_mae",
        "significant",
    ]
    assert (tmp_path / "experiments" / "ablation" / "signal_ablation_walmart.csv").exists()
    assert (tmp_path / "reports" / "signal_ablation_walmart.csv").exists()

    reg = load_registry()
    validate_registry(reg)
    wm_models = [m for m in reg.models if m.dataset_id == "walmart"]
    assert len(wm_models) >= 3

    for p in (
        tmp_path / "monitoring" / "pipeline" / "last_run.json",
        tmp_path / "monitoring" / "pipeline" / "walmart" / "last_run.json",
    ):
        assert p.exists()
        validate_pipeline_manifest(json.loads(p.read_text(encoding="utf-8")))


def test_sync_v4_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['sync_v4_walmart_artifacts.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/sync_v4_walmart_artifacts.py', run_name='__main__')\n"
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
