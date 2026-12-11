from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple
import numpy as np


@dataclass
class ConformalCalibrator:
    """
    Split / rolling Conformalized Quantile Regression (CQR) calibrator
    for asymmetric 80% prediction intervals [Q10, Q90].
    """

    target_coverage: float = 0.80
    low_offset: float = 0.0
    high_offset: float = 0.0
    empirical_coverage_before: float = 0.80
    empirical_coverage_after: float = 0.80
    sample_count: int = 0

    def fit(
        self,
        y_true: Sequence[float],
        q10_pred: Sequence[float],
        q90_pred: Sequence[float],
    ) -> "ConformalCalibrator":
        y = np.asarray(y_true, dtype=float)
        lo = np.asarray(q10_pred, dtype=float)
        hi = np.asarray(q90_pred, dtype=float)
        if len(y) == 0:
            return self

        self.sample_count = int(len(y))
        covered = (y >= lo) & (y <= hi)
        self.empirical_coverage_before = float(np.mean(covered))

        alpha = 1.0 - self.target_coverage
        scores_lo = lo - y
        scores_hi = y - hi
        # CQR symmetric/directional quantile adjustment
        q_level = min(0.99, (1.0 - alpha / 2.0) * (1.0 + 1.0 / max(1, len(y))))
        self.low_offset = float(max(0.0, np.quantile(scores_lo, min(1.0, q_level))))
        self.high_offset = float(max(0.0, np.quantile(scores_hi, min(1.0, q_level))))

        adj_lo = np.maximum(0.0, lo - self.low_offset)
        adj_hi = np.maximum(adj_lo, hi + self.high_offset)
        self.empirical_coverage_after = float(np.mean((y >= adj_lo) & (y <= adj_hi)))
        return self

    def calibrate(
        self,
        q10: Iterable[float],
        q50: Iterable[float],
        q90: Iterable[float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo = np.maximum(0.0, np.asarray(list(q10), dtype=float) - self.low_offset)
        med = np.maximum(lo, np.asarray(list(q50), dtype=float))
        hi = np.maximum(med, np.asarray(list(q90), dtype=float) + self.high_offset)
        return lo, med, hi

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "target_coverage": self.target_coverage,
            "low_offset": self.low_offset,
            "high_offset": self.high_offset,
            "empirical_coverage_before": self.empirical_coverage_before,
            "empirical_coverage_after": self.empirical_coverage_after,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, float | int]) -> "ConformalCalibrator":
        return cls(
            target_coverage=float(payload.get("target_coverage", 0.80)),
            low_offset=float(payload.get("low_offset", 0.0)),
            high_offset=float(payload.get("high_offset", 0.0)),
            empirical_coverage_before=float(
                payload.get("empirical_coverage_before", 0.80)
            ),
            empirical_coverage_after=float(
                payload.get("empirical_coverage_after", 0.80)
            ),
            sample_count=int(payload.get("sample_count", 0)),
        )


def pinball_loss(y_true: Sequence[float], y_pred: Sequence[float], q: float) -> float:
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    if len(y) == 0:
        return 0.0
    err = y - yhat
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))
