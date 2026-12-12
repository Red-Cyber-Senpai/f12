"""Tests for paired block-bootstrap signal ablation CIs (B4.4)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.ablation import compute_paired_ablation_ci, run_study_ablation


def _make_errors_frame(noise_scale: float, *, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c_idx in range(3):
        cutoff = date(2017, 1, 31) + timedelta(days=28 * c_idx)
        for s_idx in range(4):
            sid = f"{s_idx + 1}__GROCERY I"
            for h in range(1, 5):
                y = 100.0
                err = rng.normal(0.0, noise_scale)
                q50 = max(1.0, y + err)
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(days=h),
                        "horizon_step": h,
                        "model_name": "lgbm_quantile",
                        "model_version": "lgbm-1",
                        "q10": max(0.0, q50 - 5.0),
                        "q50": q50,
                        "q90": q50 + 5.0,
                        "mean": q50,
                        "y": y,
                    }
                )
    return pd.DataFrame(rows)


def test_planted_effect_significant_and_pure_noise_not_significant() -> None:
    base = _make_errors_frame(1.0, seed=1)
    worse = _make_errors_frame(15.0, seed=2)
    same_noise = _make_errors_frame(1.0, seed=3)

    sig = compute_paired_ablation_ci(base, worse, n_boot=200, seed=42)
    assert sig["delta_wql"] > 0.0
    assert sig["delta_wql_ci_low"] > 0.0
    assert sig["significant"] is True

    nonsig = compute_paired_ablation_ci(base, same_noise, n_boot=200, seed=42)
    assert nonsig["delta_wql_ci_low"] <= 0.0 <= nonsig["delta_wql_ci_high"]
    assert nonsig["significant"] is False

    # Determinism check
    sig2 = compute_paired_ablation_ci(base, worse, n_boot=200, seed=42)
    assert sig == sig2


def test_run_study_ablation_reads_per_cutoff_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    base = _make_errors_frame(1.0, seed=10)
    worse = _make_errors_frame(12.0, seed=11)

    for src, df in [("none", base), ("weather", worse)]:
        d = tmp_path / "experiments" / "ablation" / "p5" / src
        d.mkdir(parents=True)
        df.to_parquet(d / "errors_2017-01-31.parquet", index=False)

    out = run_study_ablation("p5", n_boot=100, seed=42)
    assert len(out) == 1
    assert out.iloc[0]["dropped_source"] == "weather"
    assert bool(out.iloc[0]["significant"]) is True
