"""Diagnostics, Poisson noise floor, volume-tier/family breakdowns, and skill metrics (B6.1)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics


def is_december_fold(cutoff: str | date) -> bool:
    """Return True if the 28-day window (cutoff, cutoff+28d] covers Dec 25."""
    c_date = date.fromisoformat(str(cutoff)[:10])
    end_date = c_date + timedelta(days=28)
    dec25 = date(c_date.year, 12, 25)
    return c_date < dec25 <= end_date


def poisson_noise_floor(
    panel_df: pd.DataFrame,
    train_end: str | date,
) -> dict[str, float]:
    """Compute crude Poisson lower bound mean_i(0.8 * sqrt(mu_i)) over training window."""
    end_dt = pd.to_datetime(train_end).date()
    dates = pd.to_datetime(panel_df["date"]).dt.date
    sub = panel_df[dates <= end_dt]
    if sub.empty:
        return {"mean_daily_sales": 0.0, "poisson_mae_floor": 0.0, "implied_wape": 0.0}
    mu_i = sub.groupby("series_id")["sales"].mean().clip(lower=0.0)
    floor_mae = float((0.8 * np.sqrt(mu_i)).mean())
    mean_sales = float(mu_i.mean())
    implied_wape = floor_mae / mean_sales if mean_sales > 0.0 else 0.0
    return {
        "mean_daily_sales": mean_sales,
        "poisson_mae_floor": floor_mae,
        "implied_wape": implied_wape,
    }


def compute_slice_metrics(
    df: pd.DataFrame,
    *,
    seasonal_naive_wql: float | None = None,
    mase_denom: float | None = None,
) -> dict[str, Any]:
    """Compute canonical slice metrics from a C5 errors DataFrame."""
    m = compute_metrics(df)
    total_vol = float(df["abs_y"].sum()) if "abs_y" in df.columns else float(df["y"].abs().sum())
    skill = (
        1.0 - (m["wql"] / seasonal_naive_wql)
        if seasonal_naive_wql is not None and seasonal_naive_wql > 0.0
        else np.nan
    )
    mase = (m["mae"] / mase_denom) if (mase_denom is not None and mase_denom > 0.0) else np.nan
    return {
        "n_series": int(df["series_id"].nunique()),
        "total_volume": total_vol,
        "mae": float(m["mae"]),
        "wape": float(m["wape"]),
        "wql": float(m["wql"]),
        "mase": float(mase) if not np.isnan(mase) else np.nan,
        "coverage_80": float(m["coverage_80"]),
        "bias": float(m["bias"]),
        "skill_vs_seasonal_naive": float(skill) if not np.isnan(skill) else np.nan,
    }


def volume_tier_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Break down C5 metrics by terciles of mean series sales (low, medium, high)."""
    series_means = df.groupby("series_id")["y"].mean()
    q33, q67 = np.quantile(series_means.to_numpy(), [1.0 / 3.0, 2.0 / 3.0])

    def _tier(val: float) -> str:
        if val <= q33:
            return "low"
        if val <= q67:
            return "medium"
        return "high"

    tier_map = series_means.map(_tier)
    work = df.assign(_tier=df["series_id"].map(tier_map))
    rows: list[dict[str, Any]] = []
    for tier in ("low", "medium", "high"):
        sub = work[work["_tier"] == tier]
        if sub.empty:
            continue
        m = compute_slice_metrics(sub)
        rows.append(
            {
                "tier": tier,
                "tier_mean_sales": float(sub["y"].mean()),
                **m,
            }
        )
    return pd.DataFrame(rows)


def family_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Break down C5 metrics by product family parsed from series_id='{store}__{family}'."""
    fam = df["series_id"].astype(str).str.split("__", n=1).str[1].fillna("UNKNOWN")
    rows: list[dict[str, Any]] = []
    for family, sub in df.assign(_family=fam).groupby("_family", sort=True):
        m = compute_slice_metrics(sub)
        rows.append({"family": str(family), **m})
    return pd.DataFrame(rows)
