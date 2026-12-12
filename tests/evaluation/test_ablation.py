"""Tests for signal ablation study (B2.2)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.evaluation.ablation import (
    ABLATION_VARIANTS,
    publish_ablation_report,
    run_signal_ablation,
)


def test_run_and_publish_signal_ablation_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    panel_df = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))

    # Switch to tmp_path as F12_DATA_ROOT for publishing
    monkeypatch.delenv("F12_OFFLINE", raising=False)
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    ablation_df = run_signal_ablation(
        panel_df,
        cutoff=date(2017, 7, 18),
        horizon=14,
        max_series=2,
    )
    assert len(ablation_df) == len(ABLATION_VARIANTS)
    assert np.isfinite(ablation_df["wql"]).all()
    assert np.isfinite(ablation_df["mae"]).all()
    assert (ablation_df["coverage_80"] >= 0.0).all()
    assert (ablation_df["coverage_80"] <= 1.0).all()

    base_row = ablation_df[ablation_df["variant"] == "all_signals"].iloc[0]
    assert float(base_row["delta_wql"]) == pytest.approx(0.0)
    assert float(base_row["delta_coverage_80"]) == pytest.approx(0.0)

    uri = publish_ablation_report(ablation_df)
    assert storage.exists(uri)
    assert storage.exists(uri.rsplit(".", 1)[0] + ".json")


def test_ablation_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import scripts.track_b.run_ablation as m; "
                "assert 'torch' not in sys.modules; "
                "sys.argv = ['run_ablation.py', '--help']; "
                "m.main()"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "signal ablation" in proc.stdout.lower()
