"""Tests for CovariateResidualAdapter (A2.1)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import Forecaster, HORIZON, validate_forecast_frame
from src.forecasting import load_forecaster
from src.forecasting.base import BaseForecaster
from src.forecasting.features import PAST_OBSERVED_COLS, SIGNAL_SOURCES
from src.forecasting.residual_adapter import (
    CovariateResidualAdapter,
    _eval_wql_and_mae,
    run_adapter_ablation,
)


class ConstantBaseForecaster(BaseForecaster):
    """Fast dummy base forecaster predicting constant q10/q50/q90 = 80/100/120."""

    name = "constant_base"
    version = "const-1.0"

    def fit(self, panel: pd.DataFrame, train_end: date) -> "ConstantBaseForecaster":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        sids = list(series_ids) if series_ids is not None else list(dict.fromkeys(panel["series_id"]))
        rows = []
        for sid in sids:
            for step in range(1, horizon + 1):
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": self.name,
                        "model_version": self.version,
                        "q10": 80.0,
                        "q50": 100.0,
                        "q90": 120.0,
                        "mean": 100.0,
                    }
                )
        return pd.DataFrame(rows)


def _make_promo_panel(n_series: int = 4, n_days: int = 160) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(77)
    rows = []
    for s_idx in range(n_series):
        store_nbr = s_idx + 1
        family = "GROCERY I" if s_idx % 2 == 0 else "BEVERAGES"
        sid = f"{store_nbr}__{family}"
        for d_idx in range(n_days):
            cur_date = start + timedelta(days=d_idx)
            promo = int(d_idx % 4 == 0)
            sales = 100.0 + 40.0 * promo + rng.normal(0, 1.5)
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
                    "oil_price": 50.0,
                    "transactions": 1000.0,
                    "temp_max_c": 22.0,
                    "precip_mm": 0.0,
                    "search_index": 50.0,
                    "is_closed": 0,
                }
            )
    return pd.DataFrame(rows)


def test_adapter_improves_over_base_and_no_leakage() -> None:
    panel = _make_promo_panel(n_series=4, n_days=160)
    base = ConstantBaseForecaster()

    train_cutoffs = [date(2017, 3, 15), date(2017, 4, 1)]
    base_train = pd.concat([base.predict(panel, c) for c in train_cutoffs], ignore_index=True)

    train_end = date(2017, 5, 1)
    adapter = CovariateResidualAdapter(base_forecaster=base, n_estimators=30)
    assert isinstance(adapter, Forecaster)
    adapter.fit(panel, train_end=train_end, base_forecasts=base_train)

    eval_cutoff = date(2017, 5, 1)
    base_eval = base.predict(panel, cutoff=eval_cutoff)
    adapted_eval = adapter.predict(panel, cutoff=eval_cutoff)
    validate_forecast_frame(adapted_eval)

    actuals = panel[["series_id", "date", "sales"]]
    wql_base, mae_base = _eval_wql_and_mae(base_eval, actuals)
    wql_adap, mae_adap = _eval_wql_and_mae(adapted_eval, actuals)
    assert mae_adap < mae_base
    assert wql_adap < wql_base

    # No leakage: perturb post-cutoff sales and past_observed
    perturbed = panel.copy()
    after_cutoff = pd.to_datetime(perturbed["date"]) > pd.Timestamp(eval_cutoff)
    perturbed.loc[after_cutoff, "sales"] = 999999.0
    for col in PAST_OBSERVED_COLS:
        perturbed.loc[after_cutoff, col] = -999.0

    adapted_perturbed = adapter.predict(perturbed, cutoff=eval_cutoff)
    pd.testing.assert_frame_equal(adapted_eval, adapted_perturbed)


def test_adapter_save_load_roundtrip_and_ablation(tmp_path: Path) -> None:
    panel = _make_promo_panel(n_series=4, n_days=160)
    base = ConstantBaseForecaster()
    c1, c2 = date(2017, 3, 15), date(2017, 4, 15)
    base_all = pd.concat([base.predict(panel, c) for c in (c1, c2)], ignore_index=True)

    adapter = CovariateResidualAdapter(base_forecaster=base, n_estimators=20)
    adapter.fit(panel, train_end=date(2017, 5, 14), base_forecasts=base_all)
    preds_before = adapter.predict(panel, cutoff=c2, base_forecasts=base_all)

    save_dir = tmp_path / "adapter_model"
    adapter.save(str(save_dir))
    loaded = load_forecaster(str(save_dir))
    assert isinstance(loaded, CovariateResidualAdapter)
    preds_after = loaded.predict(panel, cutoff=c2, base_forecasts=base_all)
    pd.testing.assert_frame_equal(preds_before, preds_after)

    ablation_csv = tmp_path / "p2_adapter_ablation.csv"
    ablation_df = run_adapter_ablation(
        panel, base_all, cutoffs=[c2], output_csv=ablation_csv, n_estimators=20
    )
    assert ablation_csv.exists()
    assert set(ablation_df["signal_source"]) == set(SIGNAL_SOURCES)
    assert {"wql_full", "wql_dropped", "wql_gain", "mae_gain"}.issubset(ablation_df.columns)
