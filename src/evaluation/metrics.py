"""Probabilistic and point forecast evaluation metrics (B1.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts import QUANTILES


def pinball_loss(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    q: float,
) -> np.ndarray:
    """Compute element-wise pinball (quantile) loss for quantile q."""
    y = np.asarray(y_true, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=np.float64)
    diff = y - yhat
    return np.maximum(q * diff, (q - 1.0) * diff)


def weighted_quantile_loss(
    y_true: np.ndarray | pd.Series,
    q10: np.ndarray | pd.Series,
    q50: np.ndarray | pd.Series,
    q90: np.ndarray | pd.Series,
    quantiles: tuple[float, ...] = QUANTILES,
) -> float:
    """Compute Weighted Quantile Loss (WQL) across (0.1, 0.5, 0.9)."""
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    losses = [
        pinball_loss(y, q10, quantiles[0]),
        pinball_loss(y, q50, quantiles[1]),
        pinball_loss(y, q90, quantiles[2]),
    ]
    mean_pinball = float(np.mean(losses))
    denom = float(np.mean(np.abs(y)))
    if denom <= 0.0:
        return 0.0 if mean_pinball == 0.0 else mean_pinball
    return mean_pinball / denom


def wape(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> float:
    """Compute Weighted Absolute Percentage Error: sum(|y - yhat|) / sum(|y|)."""
    y = np.asarray(y_true, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    denom = float(np.sum(np.abs(y)))
    num = float(np.sum(np.abs(y - yhat)))
    if denom <= 0.0:
        return 0.0 if num == 0.0 else num
    return num / denom


def smape(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> float:
    """Compute Symmetric Mean Absolute Percentage Error (0 when both y and yhat are 0)."""
    y = np.asarray(y_true, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    denom = np.abs(y) + np.abs(yhat)
    num = 2.0 * np.abs(y - yhat)
    terms = np.zeros_like(num, dtype=np.float64)
    np.divide(num, denom, out=terms, where=denom > 0.0)
    return float(np.mean(terms))


def compute_wmae(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    weights: np.ndarray | pd.Series | None = None,
) -> float:
    """Compute Weighted Mean Absolute Error: sum(w_i * |y_i - yhat_i|) / sum(w_i)."""
    y = np.asarray(y_true, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    w = np.ones_like(y, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return 0.0
    return float(np.sum(w * np.abs(y - yhat)) / w_sum)


def compute_mase(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_train: np.ndarray | pd.Series,
    season_length: int,
) -> float:
    """Compute Mean Absolute Scaled Error using seasonal_naive(season_length) on y_train."""
    y = np.asarray(y_true, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)
    if len(y) == 0 or len(yt) <= season_length or season_length <= 0:
        return float("nan")
    scale = float(np.mean(np.abs(yt[season_length:] - yt[:-season_length])))
    if scale <= 0.0:
        return float("nan")
    return float(np.mean(np.abs(y - yhat)) / scale)


def compute_metrics(
    df: pd.DataFrame,
    *,
    weights: np.ndarray | pd.Series | None = None,
    spec: Any | None = None,
) -> dict[str, float]:
    """Compute overall probabilistic and point metrics from a forecast or C5 errors frame."""
    del spec
    if df.empty:
        return {
            "wql": 0.0,
            "wape": 0.0,
            "smape": 0.0,
            "pinball_10": 0.0,
            "pinball_50": 0.0,
            "pinball_90": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "bias": 0.0,
            "coverage_80": 0.0,
            "mean_interval_width": 0.0,
        }

    y = df["y"].to_numpy(dtype=np.float64)
    q10 = df["q10"].to_numpy(dtype=np.float64)
    q50 = df["q50"].to_numpy(dtype=np.float64)
    q90 = df["q90"].to_numpy(dtype=np.float64)
    err = q50 - y

    if {"abs_y", "pinball_mean", "smape_term", "ae", "covered_80"}.issubset(df.columns):
        abs_y_sum = float(df["abs_y"].sum())
        pinball_sum = float(df["pinball_mean"].sum())
        ae_sum = float(df["ae"].sum())
        wql_val = (pinball_sum / abs_y_sum) if abs_y_sum > 0.0 else 0.0
        wape_val = (ae_sum / abs_y_sum) if abs_y_sum > 0.0 else 0.0
        smape_val = float(df["smape_term"].mean())
        mae_val = float(df["ae"].mean())
        cov_val = float(df["covered_80"].mean())
    else:
        wql_val = weighted_quantile_loss(y, q10, q50, q90)
        wape_val = wape(y, q50)
        smape_val = smape(y, q50)
        mae_val = float(np.mean(np.abs(err)))
        cov_val = float(np.mean((y >= q10) & (y <= q90)))

    out = {
        "wql": wql_val,
        "wape": wape_val,
        "smape": smape_val,
        "pinball_10": float(np.mean(pinball_loss(y, q10, 0.1))),
        "pinball_50": float(np.mean(pinball_loss(y, q50, 0.5))),
        "pinball_90": float(np.mean(pinball_loss(y, q90, 0.9))),
        "mae": mae_val,
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "coverage_80": cov_val,
        "mean_interval_width": float(np.mean(q90 - q10)),
    }
    w_arr = weights if weights is not None else (df["weight"] if "weight" in df.columns else None)
    if w_arr is not None:
        out["wmae"] = compute_wmae(y, q50, w_arr)
    return out
