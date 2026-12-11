import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import rolling_origin_backtest
from src.evaluation.baselines import seasonal_naive_forecast
from src.evaluation.masking import mask_future_panel
from src.evaluation.metrics import bias, coverage, evaluate_forecasts, mase, wql


def test_metrics_basic():
    y_true = np.array([10.0, 20.0, 30.0])
    q10 = np.array([8.0, 18.0, 28.0])
    q50 = np.array([10.0, 20.0, 30.0])
    q90 = np.array([12.0, 22.0, 32.0])

    assert wql(y_true, q50, 0.5) == pytest.approx(0.0)
    assert coverage(y_true, q10, q90) == pytest.approx(1.0)
    assert bias(y_true, q50) == pytest.approx(0.0)
    assert mase(y_true, q50, y_true, season_length=1) == pytest.approx(0.0)

    summary = evaluate_forecasts(y_true, q10, q50, q90, y_train=y_true, season_length=1)
    assert summary["coverage_80"] == pytest.approx(1.0)


def test_mask_future_panel():
    df = pd.DataFrame({
        "date": ["2017-01-01", "2017-01-02", "2017-01-03"],
        "sales": [1.0, 2.0, 3.0],
    })
    masked = mask_future_panel(df, "2017-01-02")
    assert len(masked) == 2


def test_rolling_origin_backtest_with_seasonal_naive():
    dates = pd.date_range("2017-01-01", periods=20, freq="D")
    df = pd.DataFrame({
        "store_nbr": [1] * 20,
        "family": ["GROCERY I"] * 20,
        "date": dates,
        "sales": [float(i % 7 + 10) for i in range(20)],
    })
    res = rolling_origin_backtest(
        df,
        seasonal_naive_forecast,
        cutoffs=["2017-01-14"],
        horizon=5,
    )
    assert res["num_folds"] == 1
    assert res["folds"][0]["rows"] == 5
