"""Tests for diagnostics, Poisson noise floor, hierarchy metrics, and truth table (B6.1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.track_b.build_results_table import build_results_truth_table
from src.evaluation.diagnostics import (
    is_december_fold,
    poisson_noise_floor,
    volume_tier_breakdown,
)
from src.evaluation.hierarchy import compute_hierarchy_metrics


def test_poisson_noise_floor_and_december_flag() -> None:
    assert is_december_fold("2016-12-06") is True
    assert is_december_fold("2017-01-31") is False

    panel = pd.DataFrame(
        {
            "series_id": ["1__A", "1__A", "2__B", "2__B"],
            "date": [date(2017, 1, 1), date(2017, 1, 2), date(2017, 1, 1), date(2017, 1, 2)],
            "sales": [100.0, 100.0, 400.0, 400.0],
        }
    )
    nf = poisson_noise_floor(panel, "2017-01-02")
    # 0.8 * sqrt(100) = 8.0, 0.8 * sqrt(400) = 16.0 -> mean = 12.0
    assert nf["poisson_mae_floor"] == pytest.approx(12.0)
    assert nf["mean_daily_sales"] == pytest.approx(250.0)


def test_volume_tiers_and_hierarchy_no_intervals() -> None:
    df = pd.DataFrame(
        {
            "series_id": ["1__A", "1__A", "2__A", "2__B", "3__B", "3__B"],
            "date": [date(2017, 7, 19)] * 6,
            "q10": [8.0, 8.0, 45.0, 45.0, 180.0, 180.0],
            "q50": [10.0, 10.0, 50.0, 50.0, 200.0, 200.0],
            "q90": [12.0, 12.0, 55.0, 55.0, 220.0, 220.0],
            "y": [10.0, 10.0, 50.0, 80.0, 200.0, 200.0],
            "ae": [0.0] * 6,
            "abs_y": [10.0, 10.0, 50.0, 50.0, 200.0, 200.0],
            "pinball_mean": [0.0] * 6,
            "smape_term": [0.0] * 6,
            "covered_80": [True] * 6,
        }
    )
    tiers = volume_tier_breakdown(df)
    assert set(tiers["tier"]) == {"low", "medium", "high"}

    hier = compute_hierarchy_metrics(df)
    assert list(hier["level"]) == ["series", "store_total", "family_total", "chain_total"]
    assert "coverage_80" not in hier.columns


def test_build_results_truth_table_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    out_csv = tmp_path / "results_truth_table.csv"
    df = build_results_truth_table(output_path=out_csv)
    assert out_csv.exists()
    assert "holdout" in set(df["slice_type"])
    assert "noise_floor" in set(df["slice_type"])
