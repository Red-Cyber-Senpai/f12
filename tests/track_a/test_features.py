"""Tests for direct multi-horizon feature builder (A1.1)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.forecasting.features import (
    FEATURE_SIGNAL_SOURCE,
    KNOWN_FUTURE_COLS,
    PAST_OBSERVED_COLS,
    SIGNAL_SOURCES,
    STATIC_COLS,
    build_direct_features,
    get_feature_signal_sources,
    mask_panel_for_inference,
)


def _make_c1_panel(n_series: int = 4, n_days: int = 400) -> pd.DataFrame:
    start = date(2016, 1, 1)
    rng = np.random.default_rng(123)
    rows = []
    for s_idx in range(n_series):
        store_nbr = s_idx + 1
        family = "GROCERY I" if s_idx % 2 == 0 else "BEVERAGES"
        sid = f"{store_nbr}__{family}"
        for d_idx in range(n_days):
            cur_date = start + timedelta(days=d_idx)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur_date,
                    "store_nbr": store_nbr,
                    "family": family,
                    "store_type": "A",
                    "city": "Quito",
                    "state": "Pichincha",
                    "cluster": 1,
                    "sales": float(100.0 + d_idx * 0.1 + rng.normal(0, 1.0)),
                    "onpromotion": int(d_idx % 5 == 0),
                    "is_holiday_national": 0,
                    "is_holiday_regional": 0,
                    "is_holiday_local": 0,
                    "is_workday": 1,
                    "is_payday": int(cur_date.day == 15),
                    "event_flag": 0,
                    "oil_price": float(50.0 + 0.01 * d_idx),
                    "transactions": float(1000 + d_idx),
                    "temp_max_c": 22.5,
                    "precip_mm": 0.0,
                    "search_index": 45.0,
                    "is_closed": 0,
                }
            )
    return pd.DataFrame(rows)


def test_build_direct_features_shape_and_signal_sources() -> None:
    panel = _make_c1_panel(n_series=4, n_days=400)
    cutoff = date(2017, 1, 5)  # > 364 days from 2016-01-01
    feats = build_direct_features(panel, cutoff=cutoff, horizon=28)

    assert len(feats) == 4 * 28
    for col in (
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "lag_364",
        "rolling_mean_7",
        "rolling_std_7",
        "rolling_mean_28",
        "rolling_std_28",
        "horizon_step",
        *KNOWN_FUTURE_COLS,
        *PAST_OBSERVED_COLS,
        *STATIC_COLS,
    ):
        assert col in feats.columns
    assert feats["lag_364"].notna().all()

    sources = get_feature_signal_sources(feats.columns)
    assert set(sources.values()).issubset(set(SIGNAL_SOURCES))
    assert all(v in SIGNAL_SOURCES for v in FEATURE_SIGNAL_SOURCE.values())


def test_build_direct_features_no_leakage_from_post_cutoff_target_or_past() -> None:
    panel = _make_c1_panel(n_series=4, n_days=400)
    cutoff = date(2017, 1, 5)
    baseline = build_direct_features(panel, cutoff=cutoff, horizon=28)

    perturbed = panel.copy()
    after_cutoff = pd.to_datetime(perturbed["date"]) > pd.Timestamp(cutoff)
    perturbed.loc[after_cutoff, "sales"] = 999999.0
    for col in PAST_OBSERVED_COLS:
        perturbed.loc[after_cutoff, col] = -999.0

    after = build_direct_features(perturbed, cutoff=cutoff, horizon=28)
    pd.testing.assert_frame_equal(baseline, after)


def test_build_direct_features_uses_known_future_at_target_date() -> None:
    panel = _make_c1_panel(n_series=2, n_days=400)
    cutoff = date(2017, 1, 5)
    target_date = cutoff + timedelta(days=3)

    modified = panel.copy()
    mask = pd.to_datetime(modified["date"]) == pd.Timestamp(target_date)
    modified.loc[mask, "onpromotion"] = 42

    feats = build_direct_features(modified, cutoff=cutoff, horizon=28)
    step3 = feats[feats["horizon_step"] == 3]
    assert (step3["onpromotion"] == 42).all()


def test_mask_panel_for_inference() -> None:
    panel = _make_c1_panel(n_series=2, n_days=400)
    cutoff = date(2017, 1, 5)
    horizon = 28
    masked = mask_panel_for_inference(panel, cutoff=cutoff, horizon=horizon)

    m_dates = pd.to_datetime(masked["date"]).dt.date
    assert m_dates.max() <= cutoff + timedelta(days=horizon)

    pre = masked[m_dates <= cutoff]
    post = masked[m_dates > cutoff]
    assert pre["sales"].notna().all()
    assert post["sales"].isna().all()
    for col in PAST_OBSERVED_COLS:
        assert pre[col].notna().all()
        assert post[col].isna().all()
    for col in KNOWN_FUTURE_COLS:
        assert post[col].notna().all()
