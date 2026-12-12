"""Tests for vectorized probabilistic inventory engine (B4.5)."""

from __future__ import annotations

import math
import time
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from src.inventory import InventoryParams, compute_recommendations, load_inventory_params


def test_hand_computed_inventory_math() -> None:
    params = load_inventory_params()
    assert params.lead_time_days == 7
    assert params.rho == pytest.approx(0.3)

    # 1 series, 7 days, constant q10=80, q50=100, q90=120
    df = pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"] * 7,
            "horizon_step": list(range(1, 8)),
            "q10": [80.0] * 7,
            "q50": [100.0] * 7,
            "q90": [120.0] * 7,
        }
    )
    on_hand = pd.Series({"1__GROCERY I": 750.0})
    rec = compute_recommendations(df, params=params, on_hand=on_hand)
    assert len(rec) == 1
    row = rec.iloc[0]

    sigma_t = (120.0 - 80.0) / (2.0 * 1.2816)
    expected_mu_L = 700.0
    expected_sigma_L = math.sqrt((1.0 - 0.3) * 7.0 * (sigma_t**2) + 0.3 * ((7.0 * sigma_t) ** 2))
    z_95 = NormalDist().inv_cdf(0.95)
    expected_ss = z_95 * expected_sigma_L
    expected_rop = expected_mu_L + expected_ss
    expected_risk = 1.0 - NormalDist().cdf((750.0 - expected_mu_L) / expected_sigma_L)

    assert float(row["mu_L"]) == pytest.approx(expected_mu_L, rel=1e-5)
    assert float(row["sigma_L"]) == pytest.approx(expected_sigma_L, rel=1e-5)
    assert float(row["safety_stock"]) == pytest.approx(expected_ss, rel=1e-5)
    assert float(row["reorder_point"]) == pytest.approx(expected_rop, rel=1e-5)
    assert float(row["stockout_risk"]) == pytest.approx(expected_risk, rel=1e-5)
    assert bool(row["on_hand_assumed"]) is False
    assert row["action"] == "reorder_now"


def test_zero_demand_and_missing_on_hand() -> None:
    df = pd.DataFrame(
        {
            "series_id": ["1__BOOKS"] * 7,
            "horizon_step": list(range(1, 8)),
            "q10": [0.0] * 7,
            "q50": [0.0] * 7,
            "q90": [0.0] * 7,
        }
    )
    rec = compute_recommendations(df, params=InventoryParams(), on_hand=None)
    row = rec.iloc[0]
    assert bool(row["on_hand_assumed"]) is True
    assert float(row["stockout_risk"]) == pytest.approx(0.0)
    assert np.isfinite(row["reorder_point"])


def test_vectorized_performance_48412_rows() -> None:
    n_series = 1729
    horizon = 28
    sids = np.repeat([f"{i}__FAM" for i in range(n_series)], horizon)
    steps = np.tile(np.arange(1, horizon + 1), n_series)
    df = pd.DataFrame(
        {
            "series_id": sids,
            "horizon_step": steps,
            "q10": np.full(len(sids), 40.0, dtype=np.float32),
            "q50": np.full(len(sids), 50.0, dtype=np.float32),
            "q90": np.full(len(sids), 60.0, dtype=np.float32),
        }
    )
    t0 = time.perf_counter()
    rec = compute_recommendations(df)
    elapsed = time.perf_counter() - t0
    assert len(rec) == n_series
    assert elapsed < 2.0, f"Inventory engine took {elapsed:.3f}s (>= 2.0s)"
