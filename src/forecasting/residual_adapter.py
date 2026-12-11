import os
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)

ADAPTER_FEATURES: List[str] = [
    "onpromotion",
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "has_holiday",
    "has_event",
    "dcoilwtico",
    "weather_temp_anomaly_lag1",
    "weather_heavy_rain_lag1",
    "news_tone_lag1",
    "search_interest_lag1",
]


def extract_adapter_matrix(df: pd.DataFrame) -> np.ndarray:
    frame = df.copy()
    for col in ADAPTER_FEATURES:
        if col not in frame.columns:
            frame[col] = 0.0
    return (
        frame[ADAPTER_FEATURES]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )


class CovariateResidualAdapter:
    """
    Lightweight continually-adaptable covariate adapter trained on
    foundation-model residuals: y_actual - y_foundation_q50.
    Uses StandardScaler + Ridge so feature attributions reflect centered anomalies.
    """

    def __init__(self, adapter_id: str = "foundation_covariate_adapter", alpha: float = 25.0):
        self.adapter_id = adapter_id
        self.alpha = alpha
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        self.is_fitted = False
        self.train_samples = 0
        self.feature_names = list(ADAPTER_FEATURES)

    def fit(self, X_df: pd.DataFrame, residuals: Sequence[float], sample_weight: Optional[Sequence[float]] = None) -> "CovariateResidualAdapter":
        X = extract_adapter_matrix(X_df)
        y = np.asarray(residuals, dtype=float)
        if len(X) == 0:
            return self
        self.model.fit(X, y, ridge__sample_weight=sample_weight)
        self.is_fitted = True
        self.train_samples = int(len(X))
        return self

    def predict_adjustment(self, X_df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or len(X_df) == 0:
            return np.zeros(len(X_df), dtype=float)
        X = extract_adapter_matrix(X_df)
        adj = self.model.predict(X)
        # Bound residual adjustment for stability on volatile series
        return np.clip(adj, -500.0, 500.0)

    def feature_contributions(self, X_row_df: pd.DataFrame) -> Dict[str, float]:
        if not self.is_fitted or len(X_row_df) == 0:
            return {f: 0.0 for f in self.feature_names}
        X = extract_adapter_matrix(X_row_df.iloc[:1])
        scaler = self.model.named_steps["scaler"]
        ridge = self.model.named_steps["ridge"]
        X_scaled = scaler.transform(X)[0]
        contribs = X_scaled * ridge.coef_
        return {
            name: float(val) for name, val in zip(self.feature_names, contribs)
        }

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or (
            PROJECT_ROOT / "models" / "adapters" / f"{self.adapter_id}.pkl"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(self, f)
        return target

    @classmethod
    def load(cls, path: Path) -> "CovariateResidualAdapter":
        with open(path, "rb") as f:
            return pickle.load(f)
