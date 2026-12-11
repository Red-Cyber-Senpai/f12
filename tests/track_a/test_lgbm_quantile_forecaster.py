"""Tests for LGBMQuantileForecaster (A1.2)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts.forecasting import Forecaster, validate_forecast_frame
from src.forecasting import build_forecaster, load_forecaster
from src.forecasting.features import PAST_OBSERVED_COLS
from src.forecasting.lgbm_quantile_forecaster import LGBMQuantileForecaster


def _make_c1_panel(n_series: int = 4, n_days: int = 180) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(99)
    rows = []
    for s_idx in range(n_series):
        store_nbr = s_idx + 1
        family = "GROCERY I" if s_idx % 2 == 0 else "BEVERAGES"
        sid = f"{store_nbr}__{family}"
        for d_idx in range(n_days):
            cur_date = start + timedelta(days=d_idx)
            promo = int(d_idx % 7 == 0)
            sales = (
                80.0
                + 15.0 * np.sin(2 * np.pi * d_idx / 7.0)
                + 20.0 * promo
                + rng.normal(0, 3.0)
            )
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
                    "sales": float(max(0.0, sales)),
                    "onpromotion": promo,
                    "is_holiday_national": 0,
                    "is_holiday_regional": 0,
                    "is_holiday_local": 0,
                    "is_workday": 1,
                    "is_payday": int(cur_date.day == 15),
                    "event_flag": 0,
                    "oil_price": float(50.0 + 0.02 * d_idx),
                    "transactions": float(1000 + d_idx),
                    "temp_max_c": 22.0,
                    "precip_mm": 0.5,
                    "search_index": 50.0,
                    "is_closed": 0,
                }
            )
    return pd.DataFrame(rows)


def test_lgbm_fit_predict_and_no_leakage() -> None:
    panel = _make_c1_panel(n_series=4, n_days=180)
    train_end = date(2017, 5, 20)
    cutoff = date(2017, 5, 20)

    model = LGBMQuantileForecaster(n_estimators=20)
    assert isinstance(model, Forecaster)
    assert model.fit(panel, train_end=train_end) is model

    preds = model.predict(panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 4 * 28

    # Perturb post-cutoff sales and past_observed -> predictions must be identical
    perturbed = panel.copy()
    after_cutoff = pd.to_datetime(perturbed["date"]) > pd.Timestamp(cutoff)
    perturbed.loc[after_cutoff, "sales"] = 999999.0
    for col in PAST_OBSERVED_COLS:
        perturbed.loc[after_cutoff, col] = -999.0

    preds_perturbed = model.predict(perturbed, cutoff=cutoff, horizon=28)
    pd.testing.assert_frame_equal(preds, preds_perturbed)


def test_lgbm_factory_and_save_load_roundtrip(tmp_path: Path) -> None:
    panel = _make_c1_panel(n_series=4, n_days=180)
    cutoff = date(2017, 5, 20)

    model = build_forecaster("lgbm_quantile", n_estimators=20)
    assert isinstance(model, LGBMQuantileForecaster)
    model.fit(panel, train_end=cutoff)
    preds_before = model.predict(panel, cutoff=cutoff, horizon=28)

    save_dir = tmp_path / "lgbm_model"
    model.save(str(save_dir))
    loaded = load_forecaster(str(save_dir))
    assert isinstance(loaded, LGBMQuantileForecaster)

    preds_after = loaded.predict(panel, cutoff=cutoff, horizon=28)
    pd.testing.assert_frame_equal(preds_before, preds_after)


def test_lgbm_dropped_signal_sources() -> None:
    panel = _make_c1_panel(n_series=4, n_days=180)
    cutoff = date(2017, 5, 20)

    model = LGBMQuantileForecaster(
        n_estimators=20, dropped_signal_sources=["weather"]
    )
    model.fit(panel, train_end=cutoff)
    assert "temp_max_c" not in model._feature_cols
    assert "precip_mm" not in model._feature_cols

    preds = model.predict(panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
