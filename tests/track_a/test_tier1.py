"""Tests for Tier-1 online conformal calibration, weight smoothing, and shock classifier (A4.4)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.adaptation.shock_classifier import classify_shock
from src.contracts.forecasting import validate_forecast_frame
from src.forecasting.online_conformal import OnlineConformal, reweight_router_weights


def _make_fc_and_actuals(half_width: float, spread_y: float = 12.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(11)
    cutoff = date(2017, 1, 1)
    fc_rows = []
    act_rows = []
    for step in range(1, 29):
        t_date = cutoff + timedelta(days=step)
        y = float(100.0 + rng.normal(0, spread_y))
        act_rows.append({"series_id": "1__GROCERY I", "date": t_date, "family": "GROCERY I", "sales": max(0.0, y)})
        fc_rows.append(
            {
                "series_id": "1__GROCERY I",
                "cutoff": cutoff,
                "date": t_date,
                "horizon_step": step,
                "model_name": "ens",
                "model_version": "ens-1",
                "q10": 100.0 - half_width,
                "q50": 100.0,
                "q90": 100.0 + half_width,
                "mean": 100.0,
            }
        )
    return pd.DataFrame(fc_rows), pd.DataFrame(act_rows)


def test_online_conformal_widens_and_narrows_preserving_order() -> None:
    # Under-covering: half_width=2.0 vs spread_y=12.0
    fc_narrow, act = _make_fc_and_actuals(half_width=2.0, spread_y=12.0)
    oc = OnlineConformal(alpha_target=0.20, eta=0.1)
    for _ in range(3):
        oc.update(fc_narrow, act)
    assert oc.get_scale("GROCERY I") > 1.0
    cal_narrow = oc.calibrate(fc_narrow, act)
    validate_forecast_frame(cal_narrow)
    assert (cal_narrow["q90"] - cal_narrow["q10"] > fc_narrow["q90"] - fc_narrow["q10"]).all()

    # Over-covering: half_width=40.0 vs spread_y=2.0
    fc_wide, act_tight = _make_fc_and_actuals(half_width=40.0, spread_y=2.0)
    oc2 = OnlineConformal(alpha_target=0.20, eta=0.1)
    for _ in range(3):
        oc2.update(fc_wide, act_tight)
    assert oc2.get_scale("GROCERY I") < 1.0
    cal_wide = oc2.calibrate(fc_wide, act_tight)
    validate_forecast_frame(cal_wide)
    assert (cal_wide["q90"] - cal_wide["q10"] < fc_wide["q90"] - fc_wide["q10"]).all()


def test_reweight_router_weights_caps_step_delta_and_sums_to_one() -> None:
    prev = {"timesfm": 0.5, "chronos_bolt": 0.3, "lgbm_quantile": 0.2}
    recent_pinball = {"timesfm": 0.01, "chronos_bolt": 10.0, "lgbm_quantile": 10.0}
    updated = reweight_router_weights(prev, recent_pinball, max_step_delta=0.2)
    np.testing.assert_allclose(sum(updated.values()), 1.0)
    for k in prev:
        assert abs(updated[k] - prev[k]) <= 0.2 + 1e-6


def test_classify_shock_transient_vs_persistent() -> None:
    assert classify_shock([{"trigger": False, "share_series_drifting": 0.0}]) == ("none", 0)
    assert classify_shock([{"trigger": True, "share_series_drifting": 0.20, "mean_bias": -15.0}]) == (
        "transient",
        1,
    )
    assert classify_shock(
        [
            {"trigger": True, "share_series_drifting": 0.20, "mean_bias": -15.0},
            {"trigger": True, "share_series_drifting": 0.25, "mean_bias": -18.0},
        ]
    ) == ("persistent", 2)


def test_tier1_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.forecasting.online_conformal, src.adaptation.shock_classifier; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
