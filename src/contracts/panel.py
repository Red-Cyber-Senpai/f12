"""C1 (Unified Panel) contract: schema, calendar constants, and validator."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from src.contracts import ContractError, HORIZON, QUANTILES, SIGNAL_SOURCES

SCHEMA_VERSION = 1

KEY_COLS: tuple[str, ...] = ("series_id", "date")
STATIC_COLS: tuple[str, ...] = (
    "store_nbr",
    "family",
    "store_type",
    "city",
    "state",
    "cluster",
)
KNOWN_FUTURE_COLS: tuple[str, ...] = (
    "onpromotion",
    "is_holiday_national",
    "is_holiday_regional",
    "is_holiday_local",
    "is_workday",
    "is_payday",
    "event_flag",
)
PAST_OBSERVED_COLS: tuple[str, ...] = (
    "oil_price",
    "transactions",
    "temp_max_c",
    "precip_mm",
    "search_index",
)
FLAG_COLS: tuple[str, ...] = ("is_closed",)
TARGET_COL: str = "sales"

ALL_PANEL_COLS: tuple[str, ...] = (
    KEY_COLS
    + STATIC_COLS
    + (TARGET_COL,)
    + KNOWN_FUTURE_COLS
    + PAST_OBSERVED_COLS
    + FLAG_COLS
)

SIGNAL_SOURCE: dict[str, str] = {
    "store_nbr": "static",
    "family": "static",
    "store_type": "static",
    "city": "static",
    "state": "static",
    "cluster": "static",
    "onpromotion": "promotion",
    "is_holiday_national": "calendar",
    "is_holiday_regional": "calendar",
    "is_holiday_local": "calendar",
    "is_workday": "calendar",
    "is_payday": "calendar",
    "event_flag": "calendar",
    "oil_price": "macro_oil",
    "transactions": "store_traffic",
    "temp_max_c": "weather",
    "precip_mm": "weather",
    "search_index": "search_trends",
}

# Fixed evaluation calendar (data ends 2017-08-15)
BACKTEST_CUTOFFS: list[date] = [
    date(2017, 1, 31),
    date(2017, 2, 28),
    date(2017, 3, 28),
    date(2017, 4, 25),
    date(2017, 5, 23),
    date(2017, 6, 20),
]
BACKTEST_CUTOFFS_EXT: list[date] = [
    date(2016, 8, 16),
    date(2016, 9, 13),
    date(2016, 10, 11),
    date(2016, 11, 8),
    date(2016, 12, 6),
    date(2017, 1, 3),
    date(2017, 1, 31),
    date(2017, 2, 28),
    date(2017, 3, 28),
    date(2017, 4, 25),
    date(2017, 5, 23),
    date(2017, 6, 20),
]
HOLDOUT_CUTOFF: date = date(2017, 7, 18)
REPLAY_START: date = date(2015, 7, 1)
REPLAY_END: date = date(2017, 7, 18)

_INT_COLS: tuple[str, ...] = (
    "store_nbr",
    "cluster",
    "onpromotion",
    "is_holiday_national",
    "is_holiday_regional",
    "is_holiday_local",
    "is_workday",
    "is_payday",
    "event_flag",
    "is_closed",
)
_FLOAT_COLS: tuple[str, ...] = (
    "sales",
    "oil_price",
    "transactions",
    "temp_max_c",
    "precip_mm",
    "search_index",
)
_STR_COLS: tuple[str, ...] = (
    "series_id",
    "family",
    "store_type",
    "city",
    "state",
)


def validate_panel(
    df: pd.DataFrame,
    *,
    meta: dict[str, Any] | None = None,
    spec: Any | None = None,
) -> None:
    """Validate a C1 panel DataFrame (Favorita v1/v2/v3 or DatasetSpec), raising ContractError."""
    if df.empty:
        raise ContractError("Panel DataFrame must not be empty.")

    if spec is not None and spec.dataset_id != "favorita":
        req_cols = (
            ("series_id", "date", spec.target_col)
            + tuple(spec.static_cols)
            + tuple(spec.known_future_cols)
            + tuple(spec.past_observed_cols)
        )
        missing = [col for col in req_cols if col not in df.columns]
        if missing:
            raise ContractError(f"Panel ({spec.dataset_id}) is missing required columns: {missing}")
        if df["series_id"].isna().any() or df["date"].isna().any():
            raise ContractError("Panel key columns ('series_id', 'date') must not contain nulls.")
        if df[spec.target_col].isna().any() or (df[spec.target_col] < 0).any():
            raise ContractError(f"Target column '{spec.target_col}' must be non-null and >= 0.")
        dates = pd.to_datetime(df["date"])
        if df.assign(_date=dates).duplicated(subset=["series_id", "_date"]).any():
            raise ContractError("Panel contains duplicate (series_id, date) keys.")
        step_days = 7 if str(spec.freq).startswith("W") else 1
        for series_id, grp in df.assign(_date=dates).groupby("series_id", sort=False):
            s_dates = grp["_date"].sort_values()
            expected_len = int((s_dates.iloc[-1] - s_dates.iloc[0]).days // step_days) + 1
            if len(s_dates) != expected_len:
                raise ContractError(
                    f"Series '{series_id}' has {spec.freq} date gaps: {len(s_dates)} rows across {expected_len} periods."
                )
        if meta is not None and "n_series" in meta:
            actual_series = int(df["series_id"].nunique())
            if actual_series != int(meta["n_series"]):
                raise ContractError(
                    f"Panel n_series mismatch: expected {meta['n_series']}, got {actual_series}."
                )
        return

    missing = [col for col in ALL_PANEL_COLS if col not in df.columns]
    if missing:
        raise ContractError(f"Panel is missing required columns: {missing}")

    if df["series_id"].isna().any() or df["date"].isna().any():
        raise ContractError("Panel key columns ('series_id', 'date') must not contain nulls.")

    for col in _STR_COLS:
        if not (
            pd.api.types.is_string_dtype(df[col].dtype)
            or pd.api.types.is_object_dtype(df[col].dtype)
        ):
            raise ContractError(f"Column '{col}' must be string dtype, got {df[col].dtype}.")

    for col in _INT_COLS:
        if not pd.api.types.is_integer_dtype(df[col].dtype):
            raise ContractError(f"Column '{col}' must be integer dtype, got {df[col].dtype}.")

    for col in _FLOAT_COLS:
        if not pd.api.types.is_float_dtype(df[col].dtype):
            raise ContractError(f"Column '{col}' must be float dtype, got {df[col].dtype}.")

    for col in ("temp_max_c_fc", "precip_mm_fc"):
        if col in df.columns and not pd.api.types.is_float_dtype(df[col].dtype):
            raise ContractError(f"Column '{col}' must be float dtype, got {df[col].dtype}.")
    if "search_trends_missing" in df.columns and not pd.api.types.is_integer_dtype(
        df["search_trends_missing"].dtype
    ):
        raise ContractError(
            f"Column 'search_trends_missing' must be integer dtype, got {df['search_trends_missing'].dtype}."
        )
    for col in (
        "is_closed_future",
        "days_to_holiday",
        "days_since_holiday",
        "holiday_window",
        "is_dec24",
        "is_dec31",
    ):
        if col in df.columns and not pd.api.types.is_integer_dtype(df[col].dtype):
            raise ContractError(f"Column '{col}' must be integer dtype, got {df[col].dtype}.")

    if df[TARGET_COL].isna().any():
        raise ContractError("Target column 'sales' must not contain nulls.")
    if (df[TARGET_COL] < 0).any():
        raise ContractError("Target column 'sales' must be >= 0.")

    dates = pd.to_datetime(df["date"])
    if df.assign(_date=dates).duplicated(subset=["series_id", "_date"]).any():
        raise ContractError("Panel contains duplicate (series_id, date) keys.")

    # Continuous daily check per series_id (no gaps)
    for series_id, grp in df.assign(_date=dates).groupby("series_id", sort=False):
        s_dates = grp["_date"].sort_values()
        expected_len = int((s_dates.iloc[-1] - s_dates.iloc[0]).days) + 1
        if len(s_dates) != expected_len:
            raise ContractError(
                f"Series '{series_id}' has date gaps: {len(s_dates)} rows across {expected_len} days."
            )

    if meta is not None and "n_series" in meta:
        actual_series = int(df["series_id"].nunique())
        if actual_series != int(meta["n_series"]):
            raise ContractError(
                f"Panel n_series mismatch: expected {meta['n_series']}, got {actual_series}."
            )
