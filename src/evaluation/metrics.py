import numpy as np


def wql(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Weighted Quantile Loss for a single quantile level."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    pinball = np.maximum(quantile * err, (quantile - 1.0) * err)
    denom = np.sum(np.abs(y_true))
    return float(2.0 * np.sum(pinball) / denom) if denom > 0 else 0.0


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    season_length: int = 7,
) -> float:
    """Mean Absolute Scaled Error against seasonal naive in-sample MAE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= season_length:
        scale = float(np.mean(np.abs(np.diff(y_train)))) if len(y_train) > 1 else 1.0
    else:
        scale = float(np.mean(np.abs(y_train[season_length:] - y_train[:-season_length])))
    scale = scale if scale > 0 else 1.0
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def coverage(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> float:
    """Empirical coverage of prediction interval [q_low, q_high]."""
    y_true = np.asarray(y_true, dtype=float)
    q_low = np.asarray(q_low, dtype=float)
    q_high = np.asarray(q_high, dtype=float)
    return float(np.mean((y_true >= q_low) & (y_true <= q_high)))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean forecast bias (y_pred - y_true)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(y_pred - y_true))


def evaluate_forecasts(
    y_true: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    y_train: np.ndarray | None = None,
    season_length: int = 7,
) -> dict[str, float]:
    """Compute standard F12 evaluation metrics."""
    train_ref = y_train if y_train is not None else y_true
    return {
        "wql_10": wql(y_true, q10, 0.1),
        "wql_50": wql(y_true, q50, 0.5),
        "wql_90": wql(y_true, q90, 0.9),
        "wql_mean": float(np.mean([wql(y_true, q10, 0.1), wql(y_true, q50, 0.5), wql(y_true, q90, 0.9)])),
        "mase": mase(y_true, q50, train_ref, season_length=season_length),
        "coverage_80": coverage(y_true, q10, q90),
        "bias": bias(y_true, q50),
    }
