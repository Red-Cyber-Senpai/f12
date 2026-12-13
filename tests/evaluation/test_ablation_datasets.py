"""Tests for B6.8 dataset-aware paired bootstrap ablation CIs (Walmart + Favorita)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.contracts.dataset import get_spec
from src.evaluation.ablation import compute_paired_ablation_ci


def _make_walmart_errors(noise_scale: float, *, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c_idx in range(3):
        cutoff = date(2012, 5, 4) + timedelta(weeks=4 * c_idx)
        for s_idx in range(4):
            sid = f"{s_idx + 1}__1"
            for h in range(1, 5):
                y = 10000.0
                q50 = max(1.0, y + rng.normal(0.0, noise_scale))
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(weeks=h),
                        "horizon_step": h,
                        "model_name": "lgbm",
                        "model_version": "wal-1",
                        "q10": max(0.0, q50 - 200.0),
                        "q50": q50,
                        "q90": q50 + 200.0,
                        "mean": q50,
                        "y": y,
                        "weight": 5.0 if h == 1 else 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_walmart_ablation_emits_delta_wmae_and_significance() -> None:
    spec = get_spec("walmart")
    base = _make_walmart_errors(50.0, seed=1)
    worse = _make_walmart_errors(800.0, seed=2)
    noise = _make_walmart_errors(50.0, seed=3)

    sig = compute_paired_ablation_ci(base, worse, n_boot=150, seed=42, spec=spec)
    assert "delta_wmae" in sig
    assert "delta_wmae_ci_low" in sig
    assert sig["delta_wql"] > 0.0
    assert sig["significant"] is True

    nonsig = compute_paired_ablation_ci(base, noise, n_boot=150, seed=42, spec=spec)
    assert nonsig["significant"] is False
