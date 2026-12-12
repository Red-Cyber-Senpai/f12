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


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute overall probabilistic and point metrics from a frame with y, q10, q50, q90."""
    if df.empty:
        return {
            "wql": 0.0,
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
    return {
        "wql": weighted_quantile_loss(y, q10, q50, q90),
        "pinball_10": float(np.mean(pinball_loss(y, q10, 0.1))),
        "pinball_50": float(np.mean(pinball_loss(y, q50, 0.5))),
        "pinball_90": float(np.mean(pinball_loss(y, q90, 0.9))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "coverage_80": float(np.mean((y >= q10) & (y <= q90))),
        "mean_interval_width": float(np.mean(q90 - q10)),
    }
