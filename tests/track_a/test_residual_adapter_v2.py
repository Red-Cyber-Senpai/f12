"""Tests for CovariateResidualAdapter v2 (A4.2)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.contracts.forecasting import validate_forecast_frame
from src.evaluation.metrics import compute_metrics
from src.forecasting.residual_adapter import CovariateResidualAdapter


def _make_multiscale_panel_and_base(n_days: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(2026)
    rows = []
    # Two signal families at 10x and 10,000x scale + one noisy family where base is already exact
    specs = [
        ("1__LOW_SCALE", 1, "LOW_SCALE", 10.0, True),
        ("2__HIGH_SCALE", 2, "HIGH_SCALE", 10000.0, True),
        ("3__NOISY_ZERO", 3, "NOISY_ZERO", 500.0, False),
    ]
    for sid, store_nbr, fam, base_lvl, has_promo_lift in specs:
        for d_idx in range(n_days):
            cur = start + timedelta(days=d_idx)
            promo = int(d_idx % 4 == 0)
            if has_promo_lift:
                sales = base_lvl * (1.8 if promo else 1.0) * (1.0 + rng.normal(0, 0.01))
            else:
                sales = base_lvl + rng.normal(0, 0.5)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "store_nbr": store_nbr,
                    "family": fam,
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
                    "is_payday": int(cur.day == 15),
                    "event_flag": 0,
                    "oil_price": 50.0,
                    "transactions": 1000.0,
                    "temp_max_c": 22.0,
                    "precip_mm": 0.0,
                    "search_index": 50.0,
                    "is_closed": 0,
                }
            )
    panel = pd.DataFrame(rows)

    fc_rows = []
    for c_date in (date(2017, 2, 1), date(2017, 3, 1), date(2017, 4, 1)):
        for sid, _, _, base_lvl, _ in specs:
            for step in range(1, 29):
                fc_rows.append(
                    {
                        "series_id": sid,
                        "cutoff": c_date,
                        "date": c_date + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": "timesfm",
                        "model_version": "timesfm-zs",
                        "q10": base_lvl * 0.9,
                        "q50": base_lvl,
                        "q90": base_lvl * 1.1,
                        "mean": base_lvl,
                    }
                )
    return panel, pd.DataFrame(fc_rows)


def test_adapter_v2_gamma_zero_exact_off_switch() -> None:
    panel, base_fc = _make_multiscale_panel_and_base()
    c_train = date(2017, 2, 1)
    c_eval = date(2017, 4, 1)

    adapter = CovariateResidualAdapter(mode="v2", n_estimators=20, min_child_samples=5)
    adapter.fit(panel, train_end=date(2017, 3, 15), base_forecasts=base_fc[base_fc["cutoff"] == c_train])
    adapter.gamma_by_family_ = {"LOW_SCALE": 0.0, "HIGH_SCALE": 0.0, "NOISY_ZERO": 0.0}
    adapter.default_gamma_ = 0.0

    pred = adapter.predict(panel, cutoff=c_eval, base_forecasts=base_fc)
    validate_forecast_frame(pred)

    raw_eval = base_fc[base_fc["cutoff"] == c_eval].sort_values(["series_id", "date"]).reset_index(drop=True)
    pred_sorted = pred.sort_values(["series_id", "date"]).reset_index(drop=True)
    np.testing.assert_allclose(pred_sorted["q10"], raw_eval["q10"], atol=1e-4)
    np.testing.assert_allclose(pred_sorted["q50"], raw_eval["q50"], atol=1e-4)
    np.testing.assert_allclose(pred_sorted["q90"], raw_eval["q90"], atol=1e-4)


def test_adapter_v2_multiscale_and_family_gamma_tuning() -> None:
    panel, base_fc = _make_multiscale_panel_and_base()
    c_train = date(2017, 2, 1)
    c_val = date(2017, 3, 1)
    c_eval = date(2017, 4, 1)

    adapter = CovariateResidualAdapter(mode="v2", n_estimators=30, min_child_samples=5)
    adapter.fit(panel, train_end=date(2017, 3, 31), base_forecasts=base_fc[base_fc["cutoff"] == c_train])
    gammas = adapter.tune_family_gammas(panel, base_fc[base_fc["cutoff"] == c_val])

    assert gammas["LOW_SCALE"] > 0.0
    assert gammas["HIGH_SCALE"] > 0.0
    assert gammas["NOISY_ZERO"] == 0.0

    pred = adapter.predict(panel, cutoff=c_eval, base_forecasts=base_fc)
    validate_forecast_frame(pred)

    eval_act = panel[["series_id", "date", "sales"]].rename(columns={"sales": "y"})
    raw_eval = base_fc[base_fc["cutoff"] == c_eval].merge(eval_act, on=["series_id", "date"])
    adap_eval = pred.merge(eval_act, on=["series_id", "date"])
    assert compute_metrics(adap_eval)["wql"] < compute_metrics(raw_eval)["wql"]


def test_adapter_v2_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.forecasting.residual_adapter; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_adapter_v2_multi_cutoff_gamma_tuning_no_leakage() -> None:
    panel, base_fc = _make_multiscale_panel_and_base(n_days=140)
    c_train = date(2017, 2, 1)
    c_val_1 = date(2017, 3, 1)
    c_val_2 = date(2017, 4, 1)

    adapter = CovariateResidualAdapter(mode="v2", n_estimators=30, min_child_samples=5)
    adapter.fit(panel, train_end=date(2017, 2, 28), base_forecasts=base_fc[base_fc["cutoff"] == c_train])

    val_multi = base_fc[base_fc["cutoff"].isin([c_val_1, c_val_2])]
    gammas = adapter.tune_family_gammas(panel, val_multi)

    assert gammas["LOW_SCALE"] > 0.0
    assert gammas["HIGH_SCALE"] > 0.0
    assert gammas["NOISY_ZERO"] == 0.0
