"""Tests for Track B contracts C1, C5, C8 (B0.4)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.contracts import ContractError, HORIZON, QUANTILES, SIGNAL_SOURCES
from src.contracts.api import AdaptationRunRequest, ForecastResponse, HealthResponse
from src.contracts.errors import validate_errors_frame
from src.contracts.panel import (
    BACKTEST_CUTOFFS,
    HOLDOUT_CUTOFF,
    REPLAY_END,
    REPLAY_START,
    validate_panel,
)


def _valid_panel() -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", periods=3, freq="D").date
    return pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"] * 3,
            "date": dates,
            "store_nbr": np.array([1, 1, 1], dtype="int16"),
            "family": ["GROCERY I"] * 3,
            "store_type": ["A"] * 3,
            "city": ["Quito"] * 3,
            "state": ["Pichincha"] * 3,
            "cluster": np.array([1, 1, 1], dtype="int16"),
            "sales": np.array([10.0, 12.5, 8.0], dtype="float32"),
            "onpromotion": np.array([0, 1, 0], dtype="int32"),
            "is_holiday_national": np.array([1, 0, 0], dtype="int8"),
            "is_holiday_regional": np.array([0, 0, 0], dtype="int8"),
            "is_holiday_local": np.array([0, 0, 0], dtype="int8"),
            "is_workday": np.array([0, 1, 1], dtype="int8"),
            "is_payday": np.array([0, 0, 0], dtype="int8"),
            "event_flag": np.array([0, 0, 0], dtype="int8"),
            "oil_price": np.array([50.0, 50.5, 51.0], dtype="float32"),
            "transactions": np.array([100.0, 110.0, 95.0], dtype="float32"),
            "temp_max_c": np.array([20.0, 21.0, 19.5], dtype="float32"),
            "precip_mm": np.array([0.0, 1.2, 0.0], dtype="float32"),
            "search_index": np.array([40.0, 42.0, 41.0], dtype="float32"),
            "is_closed": np.array([0, 0, 0], dtype="int8"),
        }
    )


def _valid_errors_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"],
            "cutoff": [date(2017, 1, 31)],
            "date": [date(2017, 2, 1)],
            "horizon_step": np.array([1], dtype="int16"),
            "model_name": ["lgbm_quantile"],
            "model_version": ["lgbm-v1"],
            "q10": np.array([8.0], dtype="float32"),
            "q50": np.array([10.0], dtype="float32"),
            "q90": np.array([12.0], dtype="float32"),
            "mean": np.array([10.0], dtype="float32"),
            "y": np.array([11.0], dtype="float32"),
            "wql": np.array([0.05], dtype="float32"),
            "ae": np.array([1.0], dtype="float32"),
            "covered_80": np.array([True], dtype="bool"),
        }
    )


def test_calendar_and_shared_constants() -> None:
    assert HORIZON == 28
    assert QUANTILES == (0.1, 0.5, 0.9)
    assert len(BACKTEST_CUTOFFS) == 6
    assert HOLDOUT_CUTOFF == date(2017, 7, 18)
    assert REPLAY_START == date(2015, 7, 1)
    assert REPLAY_END == date(2017, 7, 18)
    assert "foundation_model" in SIGNAL_SOURCES


def test_validate_panel_accepts_valid() -> None:
    df = _valid_panel()
    validate_panel(df, meta={"n_series": 1})


def test_validate_panel_rejects_negative_sales() -> None:
    df = _valid_panel()
    df.loc[0, "sales"] = -1.0
    with pytest.raises(ContractError, match="sales"):
        validate_panel(df)


def test_validate_panel_rejects_date_gaps() -> None:
    df = _valid_panel().drop(index=1).reset_index(drop=True)
    with pytest.raises(ContractError, match="gaps"):
        validate_panel(df)


def test_validate_panel_rejects_duplicate_keys() -> None:
    df = _valid_panel()
    df.loc[1, "date"] = df.loc[0, "date"]
    with pytest.raises(ContractError, match="duplicate"):
        validate_panel(df)


def test_validate_panel_rejects_wrong_dtype() -> None:
    df = _valid_panel()
    df["store_nbr"] = df["store_nbr"].astype("float32")
    with pytest.raises(ContractError, match="integer dtype"):
        validate_panel(df)


def test_validate_errors_frame_accepts_valid() -> None:
    validate_errors_frame(_valid_errors_frame())


def test_validate_errors_frame_rejects_crossed_quantiles() -> None:
    df = _valid_errors_frame()
    df["q10"] = np.array([15.0], dtype="float32")
    with pytest.raises(ContractError):
        validate_errors_frame(df)


def test_validate_errors_frame_rejects_negative_wql() -> None:
    df = _valid_errors_frame()
    df["wql"] = np.array([-0.1], dtype="float32")
    with pytest.raises(ContractError, match="wql"):
        validate_errors_frame(df)


def test_api_models_c8() -> None:
    health = HealthResponse(status="ok", storage_ok=True, champion="ens-1")
    assert health.status == "ok"

    req = AdaptationRunRequest(strategy="lgbm_refit", as_of="2017-06-20")
    assert req.dry_run is True

    with pytest.raises(ValidationError):
        AdaptationRunRequest(strategy="chronos_finetune", as_of="2017-06-20")  # type: ignore[arg-type]

    resp = ForecastResponse(
        series_id="1__GROCERY I",
        model_version="ens-1",
        cutoff="2017-07-18",
        history=[],
        forecast=[],
    )
    assert resp.series_id == "1__GROCERY I"
