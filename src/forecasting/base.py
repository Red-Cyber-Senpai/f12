from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Protocol
import numpy as np


@dataclass
class QuantileForecast:
    store_nbr: int
    family: str
    horizon_dates: List[str]
    point: List[float]
    q10: List[float]
    q50: List[float]
    q90: List[float]
    model_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def enforce_monotonicity(self) -> "QuantileForecast":
        q10_arr = np.maximum(0.0, np.nan_to_num(np.asarray(self.q10, dtype=float), nan=0.0, posinf=0.0, neginf=0.0))
        q50_arr = np.maximum(0.0, np.nan_to_num(np.asarray(self.q50, dtype=float), nan=0.0, posinf=0.0, neginf=0.0))
        q90_arr = np.maximum(0.0, np.nan_to_num(np.asarray(self.q90, dtype=float), nan=0.0, posinf=0.0, neginf=0.0))
        point_arr = np.maximum(0.0, np.nan_to_num(np.asarray(self.point, dtype=float), nan=0.0, posinf=0.0, neginf=0.0))

        q50_arr = np.maximum(q50_arr, q10_arr)
        q90_arr = np.maximum(q90_arr, q50_arr)
        point_arr = np.clip(point_arr, q10_arr, q90_arr) if len(point_arr) else q50_arr

        self.q10 = q10_arr.tolist()
        self.q50 = q50_arr.tolist()
        self.q90 = q90_arr.tolist()
        self.point = point_arr.tolist()
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseForecaster(Protocol):
    model_id: str

    def predict_quantiles(
        self,
        series_df: Any,
        store_nbr: int,
        family: str,
        start_date: str,
        horizon: int = 16,
        onpromotion: int = 0,
        external_signals: Optional[Any] = None,
    ) -> QuantileForecast:
        ...
