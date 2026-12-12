"""Tests for historical replay simulator (A2.7)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest

from src.adaptation import run_replay
from src.contracts.adaptation import validate_adaptation_decision, validate_drift_report
from src.contracts.forecasting import HORIZON
from src.forecasting.base import BaseForecaster


class LevelModel(BaseForecaster):
    """Fast deterministic forecaster predicting a fixed level (or recent mean)."""

    def __init__(self, name: str, version: str, pred_val: float) -> None:
        self.name = name
        self.version = version
        self.pred_val = pred_val

    def fit(self, panel: pd.DataFrame, train_end: date) -> "LevelModel":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        cutoff_date = pd.Timestamp(cutoff).date()
        sids = list(series_ids) if series_ids is not None else list(dict.fromkeys(panel["series_id"]))
        rows = []
        for sid in sids:
            for step in range(1, horizon + 1):
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff_date,
                        "date": cutoff_date + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": self.name,
                        "model_version": self.version,
                        "q10": max(0.0, self.pred_val - 5.0),
                        "q50": self.pred_val,
                        "q90": self.pred_val + 5.0,
                        "mean": self.pred_val,
                    }
                )
        return pd.DataFrame(rows)


def test_replay_static_vs_adaptive_with_regime_shift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    start = date(2016, 1, 1)
    shift_date = date(2016, 3, 15)
    n_days = 150
    rng = np.random.default_rng(17)

    rows = []
    for d_idx in range(n_days):
        cur = start + timedelta(days=d_idx)
        base_sales = 200.0 if cur >= shift_date else 100.0
        for s_idx in range(2):
            rows.append(
                {
                    "series_id": f"{s_idx + 1}__GROCERY I",
                    "date": cur,
                    "sales": float(base_sales + rng.normal(0, 1.0)),
                    "oil_price": 50.0,
                }
            )
    panel = pd.DataFrame(rows)

    cutoffs = [start + timedelta(days=28 + 7 * k) for k in range(12)]
    initial_model = LevelModel("static_init", "init-v1", pred_val=100.0)

    def _challenger_builder(strategy: str, obs_panel: pd.DataFrame, as_of: date):
        recent_mean = float(obs_panel.sort_values("date").tail(14)["sales"].mean())
        return LevelModel("adaptive_model", f"adap-{as_of.isoformat()}", pred_val=recent_mean), f"adap-{as_of.isoformat()}"

    result = run_replay(
        panel,
        initial_model,
        cutoffs=cutoffs,
        horizon=7,
        run_id="test-replay-01",
        challenger_builder=_challenger_builder,
        config={"min_wql_gain": 0.02, "coverage_band": [0.0, 1.0]},
    )

    assert len(result["drift_reports"]) > 0
    for rep in result["drift_reports"]:
        validate_drift_report(rep)
    assert any(r.trigger for r in result["drift_reports"])

    assert len(result["decisions"]) > 0
    for dec in result["decisions"]:
        validate_adaptation_decision(dec)
    assert any(d.promoted for d in result["decisions"])

    summary_by_policy = {r["policy"]: r for r in result["summary"]}
    assert summary_by_policy["adaptive"]["mean_wql"] < summary_by_policy["static"]["mean_wql"]

    assert (tmp_path / "experiments" / "replay" / "test-replay-01" / "summary.csv").exists()
    assert (tmp_path / "experiments" / "replay" / "test-replay-01" / "summary.json").exists()


def test_replay_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runpy\n"
                "sys.argv = ['run_replay.py', '--help']\n"
                "try:\n"
                "    runpy.run_path('scripts/track_a/run_replay.py', run_name='__main__')\n"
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


def test_replay_default_challenger_diverges_from_static(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    start = date(2016, 1, 1)
    shift_date = date(2016, 3, 15)
    n_days = 140
    rng = np.random.default_rng(23)

    rows = []
    for d_idx in range(n_days):
        cur = start + timedelta(days=d_idx)
        base_sales = 200.0 if cur >= shift_date else 100.0
        for s_idx in range(2):
            rows.append(
                {
                    "series_id": f"{s_idx + 1}__GROCERY I",
                    "date": cur,
                    "sales": float(base_sales + rng.normal(0, 1.0)),
                    "oil_price": 50.0,
                }
            )
    panel = pd.DataFrame(rows)
    cutoffs = [start + timedelta(days=35 + 7 * k) for k in range(10)]
    initial_model = LevelModel("static_init", "init-v1", pred_val=100.0)

    result = run_replay(
        panel,
        initial_model,
        cutoffs=cutoffs,
        horizon=7,
        run_id="test-replay-default",
        config={"min_wql_gain": 0.01, "coverage_band": [0.0, 1.0]},
    )

    summary_by_policy = {r["policy"]: r for r in result["summary"]}
    assert summary_by_policy["adaptive"]["promotions"] >= 1
    assert summary_by_policy["adaptive"]["mean_wql"] != summary_by_policy["static"]["mean_wql"]
