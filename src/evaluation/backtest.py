from typing import Callable, Iterable
import pandas as pd

from src.evaluation.masking import mask_future_panel
from src.evaluation.metrics import evaluate_forecasts


def rolling_origin_backtest(
    panel_df: pd.DataFrame,
    forecast_fn: Callable[[pd.DataFrame, int], pd.DataFrame],
    cutoffs: Iterable[str | pd.Timestamp],
    horizon: int = 16,
) -> dict:
    """Run rolling-origin backtesting across cutoffs without future leakage."""
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    fold_results = []
    for cutoff in cutoffs:
        cutoff_ts = pd.to_datetime(cutoff).normalize()
        train_df = mask_future_panel(df, cutoff_ts)
        end_ts = cutoff_ts + pd.Timedelta(days=horizon)
        actual_df = df[(df["date"] > cutoff_ts) & (df["date"] <= end_ts)]
        if actual_df.empty or train_df.empty:
            continue

        preds_df = forecast_fn(train_df, horizon)
        preds_df["date"] = pd.to_datetime(preds_df["date"]).dt.normalize()
        merged = actual_df.merge(preds_df, on=["store_nbr", "family", "date"], how="inner")
        if merged.empty:
            continue

        metrics = evaluate_forecasts(
            y_true=merged["sales"].to_numpy(),
            q10=merged["q10"].to_numpy(),
            q50=merged["q50"].to_numpy(),
            q90=merged["q90"].to_numpy(),
            y_train=train_df["sales"].to_numpy(),
        )
        metrics["cutoff"] = str(cutoff_ts.date())
        metrics["rows"] = int(len(merged))
        fold_results.append(metrics)

    return {"folds": fold_results, "num_folds": len(fold_results)}
