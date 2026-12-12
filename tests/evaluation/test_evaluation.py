"""Tests for evaluation metrics, C5 error scoring, and CLI (B1.4)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.contracts.errors import validate_errors_frame
from src.evaluation import (
    compare_runs,
    compute_metrics,
    pinball_loss,
    score_forecasts,
    weighted_quantile_loss,
)


def test_metrics_perfect_and_known_offset() -> None:
    y = np.array([10.0, 20.0], dtype=np.float64)
    # Perfect forecast: 0.0 WQL, 0.0 MAE, 1.0 coverage
    assert weighted_quantile_loss(y, y, y, y) == pytest.approx(0.0)
    perfect_df = pd.DataFrame({"y": y, "q10": y, "q50": y, "q90": y})
    m_perf = compute_metrics(perfect_df)
    assert m_perf["wql"] == pytest.approx(0.0)
    assert m_perf["mae"] == pytest.approx(0.0)
    assert m_perf["rmse"] == pytest.approx(0.0)
    assert m_perf["coverage_80"] == pytest.approx(1.0)

    # Known offset: y=[10, 10], q10=[8, 12], q50=[10, 10], q90=[12, 14]
    # Row 0: y=10 in [8, 12] -> covered; Row 1: y=10 not in [12, 14] -> uncovered => coverage_80 = 0.5
    # pinball(0.1): row0 diff=2 -> 0.2; row1 diff=-2 -> 1.8 => mean=1.0
    # pinball(0.5): 0.0
    # pinball(0.9): row0 diff=-2 -> 0.2; row1 diff=-4 -> 0.4 => mean=0.3
    # mean_pinball = (1.0 + 0.0 + 0.3) / 3 = 1.3 / 3; denom = 10.0 => WQL = 1.3 / 30.0
    y2 = np.array([10.0, 10.0])
    q10 = np.array([8.0, 12.0])
    q50 = np.array([10.0, 10.0])
    q90 = np.array([12.0, 14.0])
    assert pinball_loss(y2, q10, 0.1).tolist() == pytest.approx([0.2, 1.8])
    df2 = pd.DataFrame({"y": y2, "q10": q10, "q50": q50, "q90": q90})
    m2 = compute_metrics(df2)
    assert m2["wql"] == pytest.approx(1.3 / 30.0)
    assert m2["coverage_80"] == pytest.approx(0.5)
    assert m2["mean_interval_width"] == pytest.approx(3.0)

    # Zero-denominator guard
    zeros = np.array([0.0, 0.0])
    assert weighted_quantile_loss(zeros, zeros, zeros, zeros) == pytest.approx(0.0)


def test_compare_runs_sorts_by_wql() -> None:
    lb = compare_runs(
        {
            "run_b": {"overall": {"wql": 0.25, "mae": 5.0}},
            "run_a": {"overall": {"wql": 0.12, "mae": 2.5}},
        }
    )
    assert list(lb["model_run"]) == ["run_a", "run_b"]


def test_score_forecasts_offline_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")

    latest = storage.read_json("f12://predictions/LATEST.json")
    forecasts_df = pd.read_parquet(storage.resolve(latest["forecasts_uri"]))
    panel_df = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))

    errors_df, summary = score_forecasts(forecasts_df, panel_df)
    validate_errors_frame(errors_df)
    assert summary["n_rows"] == len(forecasts_df)
    assert "overall" in summary
    assert len(summary["by_family"]) == 3
    assert len(summary["by_horizon"]) == 28


def test_evaluation_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import src.evaluation.cli as m; "
                "assert 'torch' not in sys.modules; "
                "sys.argv = ['cli.py', '--help']; "
                "m.main()"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Score C3 forecasts" in proc.stdout
