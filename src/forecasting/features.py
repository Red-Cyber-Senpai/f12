"""Direct multi-horizon feature builder for tabular forecasters (A1.1)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

try:
    from src.contracts.panel import (  # type: ignore[import-not-found]
        HORIZON,
        KNOWN_FUTURE_COLS,
        PAST_OBSERVED_COLS,
        SIGNAL_SOURCES,
        STATIC_COLS,
        TARGET_COL,
    )
except ImportError:
    HORIZON = 28
    TARGET_COL = "sales"
    STATIC_COLS = ("store_nbr", "family", "store_type", "city", "state", "cluster")
    KNOWN_FUTURE_COLS = (
        "onpromotion",
        "is_holiday_national",
        "is_holiday_regional",
        "is_holiday_local",
        "is_workday",
        "is_payday",
        "event_flag",
    )
    PAST_OBSERVED_COLS = (
        "oil_price",
        "transactions",
        "temp_max_c",
        "precip_mm",
        "search_index",
    )
    SIGNAL_SOURCES = (
        "calendar",
        "promotion",
        "macro_oil",
        "store_traffic",
        "weather",
        "search_trends",
        "static",
        "lag_history",
        "foundation_model",
    )

LAG_DAYS: tuple[int, ...] = (1, 7, 14, 28, 364)
ROLLING_WINDOWS: tuple[int, ...] = (7, 28)

FEATURE_SIGNAL_SOURCE: dict[str, str] = {
    "horizon_step": "calendar",
    "lag_1": "lag_history",
    "lag_7": "lag_history",
    "lag_14": "lag_history",
    "lag_28": "lag_history",
    "lag_364": "lag_history",
    "rolling_mean_7": "lag_history",
    "rolling_std_7": "lag_history",
    "rolling_mean_28": "lag_history",
    "rolling_std_28": "lag_history",
    "onpromotion": "promotion",
    "is_holiday_national": "calendar",
    "is_holiday_regional": "calendar",
    "is_holiday_local": "calendar",
    "is_workday": "calendar",
    "is_payday": "calendar",
    "event_flag": "calendar",
    "is_closed_future": "calendar",
    "days_to_holiday": "calendar",
    "days_since_holiday": "calendar",
    "holiday_window": "calendar",
    "is_dec24": "calendar",
    "is_dec31": "calendar",
    "oil_price": "macro_oil",
    "transactions": "store_traffic",
    "temp_max_c": "weather",
    "precip_mm": "weather",
    "search_index": "search_trends",
    "store_nbr": "static",
    "family": "static",
    "store_type": "static",
    "city": "static",
    "state": "static",
    "cluster": "static",
}


def get_feature_signal_sources(columns: Sequence[str]) -> dict[str, str]:
    """Return {feature_name: signal_source} for all recognized feature columns."""
    return {col: FEATURE_SIGNAL_SOURCE[col] for col in columns if col in FEATURE_SIGNAL_SOURCE}


def mask_panel_for_inference(
    panel: pd.DataFrame,
    cutoff: date,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Mask target and past_observed columns for (cutoff, cutoff + horizon] while preserving known_future."""
    cutoff_ts = pd.Timestamp(cutoff)
    end_ts = cutoff_ts + pd.Timedelta(days=horizon)

    work = panel.copy()
    date_ts = pd.to_datetime(work["date"])
    work = work[date_ts <= end_ts].copy()
    future_mask = pd.to_datetime(work["date"]) > cutoff_ts

    for col in (TARGET_COL, "unit_sales", *PAST_OBSERVED_COLS):
        if col in work.columns:
            work.loc[future_mask, col] = np.nan

    return work.reset_index(drop=True)


def build_direct_features(
    panel: pd.DataFrame,
    cutoff: date,
    horizon: int = HORIZON,
    series_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build direct multi-horizon features with one row per (series_id, horizon_step).

    Strictly uses only target and past_observed values with date <= cutoff.
    Known-future covariates are taken at the target date (cutoff + horizon_step).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    cutoff_ts = pd.Timestamp(cutoff)
    cutoff_date = cutoff_ts.date()

    work = panel.copy()
    work["_date_ts"] = pd.to_datetime(work["date"])

    if series_ids is not None:
        target_ids = list(series_ids)
        work = work[work["series_id"].isin(target_ids)]
    else:
        target_ids = list(dict.fromkeys(work["series_id"].tolist()))

    if not target_ids:
        raise ValueError("No series available for feature building.")

    history = work[work["_date_ts"] <= cutoff_ts].sort_values(["series_id", "_date_ts"])

    present_static = [c for c in STATIC_COLS if c in work.columns]
    present_past = [c for c in PAST_OBSERVED_COLS if c in work.columns]
    d2_future_cols = (
        "is_closed_future",
        "days_to_holiday",
        "days_since_holiday",
        "holiday_window",
        "is_dec24",
        "is_dec31",
    )
    present_future = [
        c for c in dict.fromkeys([*KNOWN_FUTURE_COLS, *d2_future_cols]) if c in work.columns
    ]
    target_col = TARGET_COL if TARGET_COL in work.columns else "unit_sales"

    # Per-series cutoff snapshot: lags, rolling stats, past_observed, static
    snapshot_rows: list[dict[str, Any]] = []
    grouped = {sid: grp for sid, grp in history.groupby("series_id", sort=False)}

    for sid in target_ids:
        grp = grouped.get(sid)
        row: dict[str, Any] = {"series_id": sid, "cutoff": cutoff_date}

        if grp is None or grp.empty:
            for lag in LAG_DAYS:
                row[f"lag_{lag}"] = np.nan
            for win in ROLLING_WINDOWS:
                row[f"rolling_mean_{win}"] = np.nan
                row[f"rolling_std_{win}"] = np.nan
            for col in present_past + present_static:
                row[col] = np.nan
            snapshot_rows.append(row)
            continue

        sales_by_date = grp.set_index("_date_ts")[target_col]
        for lag in LAG_DAYS:
            lag_ts = cutoff_ts - pd.Timedelta(days=lag)
            val = sales_by_date.get(lag_ts, np.nan)
            row[f"lag_{lag}"] = float(val) if pd.notna(val) else np.nan

        sales_arr = grp[target_col].to_numpy(dtype=np.float64)
        for win in ROLLING_WINDOWS:
            tail = sales_arr[-win:]
            if len(tail) == 0 or np.all(np.isnan(tail)):
                row[f"rolling_mean_{win}"] = np.nan
                row[f"rolling_std_{win}"] = np.nan
            else:
                row[f"rolling_mean_{win}"] = float(np.nanmean(tail))
                row[f"rolling_std_{win}"] = (
                    float(np.nanstd(tail, ddof=1)) if len(tail) > 1 else 0.0
                )

        for col in present_past:
            non_null = grp[col].dropna()
            row[col] = non_null.iloc[-1] if not non_null.empty else np.nan

        last_row = grp.iloc[-1]
        for col in present_static:
            row[col] = last_row[col]

        snapshot_rows.append(row)

    snapshot_df = pd.DataFrame(snapshot_rows)

    # Infer step_days (7 for weekly W-FRI, 1 for daily)
    step_days = 1
    unique_dates = np.sort(work["_date_ts"].unique())
    if len(unique_dates) >= 2:
        diffs = np.diff(unique_dates).astype("timedelta64[D]").astype(int)
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0 and int(np.median(pos_diffs)) >= 5:
            step_days = 7

    # Expand across horizon_step 1..horizon
    steps_df = pd.DataFrame(
        {
            "horizon_step": list(range(1, horizon + 1)),
            "date": [cutoff_date + timedelta(days=s * step_days) for s in range(1, horizon + 1)],
            "_date_ts": [cutoff_ts + pd.Timedelta(days=s * step_days) for s in range(1, horizon + 1)],
        }
    )

    out = snapshot_df.merge(steps_df, how="cross")

    # Join known_future covariates at target date
    if present_future:
        future_lookup = work[["series_id", "_date_ts", *present_future]].drop_duplicates(
            subset=["series_id", "_date_ts"], keep="last"
        )
        out = out.merge(future_lookup, on=["series_id", "_date_ts"], how="left")

    out = out.drop(columns=["_date_ts"]).reset_index(drop=True)
    return out


__all__ = [
    "FEATURE_SIGNAL_SOURCE",
    "LAG_DAYS",
    "ROLLING_WINDOWS",
    "build_direct_features",
    "get_feature_signal_sources",
    "mask_panel_for_inference",
]
