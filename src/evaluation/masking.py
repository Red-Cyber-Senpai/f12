"""Dataset-spec-driven future leakage masking for backtesting (B6.6)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.contracts.dataset import DatasetSpec, get_spec


def mask_future(
    panel: pd.DataFrame,
    cutoff: date,
    horizon: int | None = None,
    *,
    spec: DatasetSpec | None = None,
) -> pd.DataFrame:
    """Mask target and past_observed columns after cutoff and drop rows past cutoff + horizon."""
    ds = spec or get_spec("favorita")
    h = ds.horizon if horizon is None else horizon

    cutoff_ts = pd.Timestamp(cutoff)
    if str(ds.freq).startswith("W"):
        end_ts = cutoff_ts + pd.Timedelta(weeks=h)
    else:
        end_ts = cutoff_ts + pd.Timedelta(days=h)

    work = panel.copy()
    dates = pd.to_datetime(work["date"])
    work = work[dates <= end_ts].copy()
    post_mask = pd.to_datetime(work["date"]) > cutoff_ts

    for col in (ds.target_col, *ds.past_observed_cols):
        if col in work.columns:
            work.loc[post_mask, col] = np.nan

    return work
