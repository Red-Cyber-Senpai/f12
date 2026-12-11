"""Base forecaster utilities and C2 Forecaster Protocol re-export."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from src.contracts.forecasting import Forecaster, SCHEMA_VERSION

MANIFEST_FILENAME = "manifest.json"
MODEL_FILENAME = "model.joblib"


def resolve_uri(uri: str | Path) -> Path:
    """Resolve a local path or f12:// URI to a local filesystem Path."""
    uri_str = str(uri)
    if uri_str.startswith("f12://"):
        rel = uri_str[len("f12://") :].lstrip("/")
        try:
            from src.common import storage  # type: ignore[import-not-found]

            if hasattr(storage, "resolve_uri"):
                return Path(storage.resolve_uri(uri_str))
        except ImportError:
            pass

        data_root = os.environ.get("F12_DATA_ROOT")
        if data_root:
            return Path(data_root) / rel
        raise RuntimeError(
            f"Cannot resolve '{uri_str}': src.common.storage is not available and "
            "F12_DATA_ROOT is not set."
        )
    return Path(uri_str)


@dataclass
class QuantileForecast:
    """Legacy quantile forecast container kept for backwards compatibility."""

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
        q10_arr = np.maximum(
            0.0,
            np.nan_to_num(np.asarray(self.q10, dtype=float), nan=0.0, posinf=0.0, neginf=0.0),
        )
        q50_arr = np.maximum(
            0.0,
            np.nan_to_num(np.asarray(self.q50, dtype=float), nan=0.0, posinf=0.0, neginf=0.0),
        )
        q90_arr = np.maximum(
            0.0,
            np.nan_to_num(np.asarray(self.q90, dtype=float), nan=0.0, posinf=0.0, neginf=0.0),
        )
        point_arr = np.maximum(
            0.0,
            np.nan_to_num(np.asarray(self.point, dtype=float), nan=0.0, posinf=0.0, neginf=0.0),
        )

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


class BaseForecaster:
    """Shared save/load helper for C2 Forecaster implementations."""

    name: str = "base"
    version: str = "0.1.0"

    def save(self, uri: str) -> None:
        """Persist forecaster artifact and manifest.json to a directory URI."""
        target_dir = resolve_uri(uri)
        target_dir.mkdir(parents=True, exist_ok=True)

        model_path = target_dir / MODEL_FILENAME
        joblib.dump(self, model_path)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "model_name": getattr(self, "name", self.__class__.__name__),
            "version": getattr(self, "version", "0.0.0"),
            "class_path": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
        }
        (target_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, uri: str) -> "BaseForecaster":
        """Load a forecaster artifact from a directory URI."""
        target_dir = resolve_uri(uri)
        model_path = target_dir / MODEL_FILENAME
        return joblib.load(model_path)


__all__ = [
    "Forecaster",
    "BaseForecaster",
    "QuantileForecast",
    "MANIFEST_FILENAME",
    "MODEL_FILENAME",
    "resolve_uri",
]
