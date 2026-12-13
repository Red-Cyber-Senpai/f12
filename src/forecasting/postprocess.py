"""Post-processing helpers for C3 forecast frames (A6.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.contracts.forecasting import validate_forecast_frame

if TYPE_CHECKING:
    from src.contracts.dataset import DatasetSpec


def apply_closed_days(
    forecast_df: pd.DataFrame,
    panel: pd.DataFrame,
    spec: DatasetSpec | None = None,
) -> pd.DataFrame:
    """Zero out q10/q50/q90/mean where closed_col == 1 in panel."""
    closed_col = spec.closed_day_col if spec is not None else "is_closed_future"
    if closed_col not in panel.columns or forecast_df.empty:
        return forecast_df

    out = forecast_df.copy()
    out["_date_key"] = pd.to_datetime(out["date"]).dt.date

    pan_sub = panel[["series_id", "date", closed_col]].copy()
    pan_sub["series_id"] = pan_sub["series_id"].astype(str)
    pan_sub["_date_key"] = pd.to_datetime(pan_sub["date"]).dt.date
    pan_sub = pan_sub.drop_duplicates(subset=["series_id", "_date_key"], keep="last")

    out["_sid_key"] = out["series_id"].astype(str)
    merged = out.merge(
        pan_sub[["series_id", "_date_key", closed_col]].rename(
            columns={"series_id": "_sid_key"}
        ),
        on=["_sid_key", "_date_key"],
        how="left",
    )
    closed_mask = merged[closed_col].fillna(0).to_numpy() == 1

    if closed_mask.any():
        for col in ("q10", "q50", "q90", "mean"):
            if col in out.columns:
                vals = out[col].to_numpy().copy()
                vals[closed_mask] = 0.0
                out[col] = vals

    out = out.drop(columns=["_date_key", "_sid_key"])
    validate_forecast_frame(out)
    return out


__all__ = ["apply_closed_days"]
