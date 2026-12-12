"""C5 realized error frame builder and multi-run leaderboard comparison (B1.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.contracts.errors import ERROR_COLUMNS_V2, validate_errors_frame
from src.contracts.forecasting import FORECAST_COLUMNS
from src.evaluation.metrics import compute_metrics, pinball_loss


def score_forecasts(
    forecasts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join C3 forecasts with realized C1 panel actuals, returning (C5 errors_df, summary)."""
    f_df = forecasts_df.copy()
    p_df = panel_df[["series_id", "date", "sales", "family"]].copy()

    f_df["_join_date"] = pd.to_datetime(f_df["date"]).dt.date
    p_df["_join_date"] = pd.to_datetime(p_df["date"]).dt.date

    merged = f_df.merge(
        p_df[["series_id", "_join_date", "sales", "family"]],
        on=["series_id", "_join_date"],
        how="inner",
    ).drop(columns=["_join_date"])

    if merged.empty:
        raise ValueError("No overlapping (series_id, date) rows between forecasts and panel.")

    y = merged["sales"].to_numpy(dtype=np.float64)
    q10 = merged["q10"].to_numpy(dtype=np.float64)
    q50 = merged["q50"].to_numpy(dtype=np.float64)
    q90 = merged["q90"].to_numpy(dtype=np.float64)

    mean_pinball = (
        pinball_loss(y, q10, 0.1)
        + pinball_loss(y, q50, 0.5)
        + pinball_loss(y, q90, 0.9)
    ) / 3.0

    merged["y"] = merged["sales"].astype("float32")
    series_scale = (
        merged.groupby("series_id")["y"]
        .transform(lambda s: max(float(np.mean(np.abs(s))), 1e-8))
        .to_numpy(dtype=np.float64)
    )

    abs_y = np.abs(y)
    ae = np.abs(y - q50)
    smape_denom = abs_y + np.abs(q50)
    smape_term = np.where(smape_denom > 0.0, 2.0 * ae / smape_denom, 0.0)

    merged["wql"] = (mean_pinball / series_scale).astype("float32")
    merged["ae"] = ae.astype("float32")
    merged["covered_80"] = ((y >= q10) & (y <= q90)).astype(bool)
    merged["abs_y"] = abs_y.astype("float32")
    merged["pinball_mean"] = mean_pinball.astype("float32")
    merged["smape_term"] = smape_term.astype("float32")

    errors_df = merged[list(ERROR_COLUMNS_V2)].copy()
    validate_errors_frame(errors_df)

    scored_with_fam = merged[list(ERROR_COLUMNS_V2) + ["family"]]
    summary: dict[str, Any] = {
        "n_rows": int(len(errors_df)),
        "overall": compute_metrics(errors_df),
        "by_family": {
            str(fam): compute_metrics(grp)
            for fam, grp in scored_with_fam.groupby("family", sort=True)
        },
        "by_horizon": {
            int(h): compute_metrics(grp)
            for h, grp in errors_df.groupby("horizon_step", sort=True)
        },
    }
    return errors_df, summary


def compare_runs(run_summaries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build a sorted leaderboard DataFrame from {run_name: summary_dict}."""
    rows: list[dict[str, Any]] = []
    for run_name, summary in run_summaries.items():
        overall = summary.get("overall", summary)
        rows.append({"model_run": run_name, **overall})
    if not rows:
        return pd.DataFrame(columns=["model_run", "wql", "mae", "rmse", "bias", "coverage_80"])
    return pd.DataFrame(rows).sort_values("wql", ascending=True).reset_index(drop=True)
