"""Foundation-model context saliency via 7-day window occlusion (A3.2)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.explain import LOCAL_EXPLANATION_COLUMNS
from src.contracts.forecasting import Forecaster, HORIZON


def compute_context_saliency(
    forecaster: Forecaster,
    panel: pd.DataFrame,
    cutoff: date,
    *,
    horizon: int = HORIZON,
    series_ids: Sequence[str] | None = None,
    n_weeks: int = 8,
    model_version: str | None = None,
) -> pd.DataFrame:
    """Compute Δq50 context saliency by occluding each of the last n_weeks 7-day windows."""
    cutoff_date = pd.Timestamp(cutoff).date()
    m_version = model_version or getattr(forecaster, "version", "unknown")

    work = panel.copy()
    work["_date"] = pd.to_datetime(work["date"]).dt.date
    history = work[work["_date"] <= cutoff_date].copy()
    if series_ids is not None:
        history = history[history["series_id"].isin(list(series_ids))].copy()

    if history.empty:
        raise ValueError("No history available at or before cutoff for context saliency.")

    target_col = "sales" if "sales" in history.columns else "unit_sales"
    baseline_fc = forecaster.predict(
        history, cutoff=cutoff_date, horizon=horizon, series_ids=series_ids
    )
    base_map = baseline_fc.set_index(["series_id", "date"])["q50"].to_dict()

    # Precompute full context mean per series as fallback
    full_means = history.groupby("series_id")[target_col].mean().to_dict()

    rows: list[dict[str, Any]] = []
    for k in range(1, n_weeks + 1):
        win_end = cutoff_date - timedelta(days=7 * (k - 1))
        win_start = cutoff_date - timedelta(days=7 * k - 1)
        in_week = (history["_date"] >= win_start) & (history["_date"] <= win_end)

        week_means = (
            history[in_week].groupby("series_id")[target_col].mean().to_dict()
        )
        outside_means = (
            history[~in_week].groupby("series_id")[target_col].mean().to_dict()
        )

        occluded = history.copy()
        for sid in occluded.loc[in_week, "series_id"].unique():
            fill_val = float(outside_means.get(sid, full_means.get(sid, 0.0)))
            occluded.loc[in_week & (occluded["series_id"] == sid), target_col] = fill_val

        occ_fc = forecaster.predict(
            occluded, cutoff=cutoff_date, horizon=horizon, series_ids=series_ids
        )

        for r in occ_fc.itertuples(index=False):
            sid = str(r.series_id)
            t_date = r.date
            base_q50 = float(base_map[(sid, t_date)])
            occ_q50 = float(r.q50)
            rows.append(
                {
                    "series_id": sid,
                    "cutoff": r.cutoff,
                    "date": t_date,
                    "horizon_step": int(r.horizon_step),
                    "model_version": m_version,
                    "component": "foundation_model",
                    "feature": f"context_week_-{k}",
                    "feature_value": (
                        float(week_means[sid]) if sid in week_means else None
                    ),
                    "contribution": base_q50 - occ_q50,
                    "signal_source": "lag_history",
                    "base_value": base_q50,
                }
            )

    df = pd.DataFrame(rows, columns=list(LOCAL_EXPLANATION_COLUMNS))
    return df


def summarize_week_saliency(saliency_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean |contribution| per (series_id, feature) for SaliencyStrip."""
    work = saliency_df.copy()
    work["abs_contribution"] = work["contribution"].abs()
    summary = (
        work.groupby(["series_id", "feature"], as_index=False)["abs_contribution"]
        .mean()
        .rename(columns={"abs_contribution": "mean_abs_contribution"})
    )
    return summary.sort_values(
        ["series_id", "mean_abs_contribution"], ascending=[True, False]
    ).reset_index(drop=True)


__all__ = ["compute_context_saliency", "summarize_week_saliency"]
