"""C2 (Forecaster protocol) and C3 (Forecast frame + LATEST pointer) contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Protocol, Sequence, runtime_checkable

import pandas as pd

try:
    from src.contracts import ContractError, HORIZON
except ImportError:
    class ContractError(ValueError):
        """Raised when a contract invariant is violated."""

    HORIZON = 28

SCHEMA_VERSION = 1

FORECAST_COLUMNS: tuple[str, ...] = (
    "series_id",
    "cutoff",
    "date",
    "horizon_step",
    "model_name",
    "model_version",
    "q10",
    "q50",
    "q90",
    "mean",
)

REQUIRED_FORECAST_COLUMNS: tuple[str, ...] = FORECAST_COLUMNS[:-1]  # mean is nullable

NON_NULL_FORECAST_COLUMNS: tuple[str, ...] = (
    "series_id",
    "cutoff",
    "date",
    "horizon_step",
    "model_name",
    "model_version",
    "q10",
    "q50",
    "q90",
)


@runtime_checkable
class Forecaster(Protocol):
    """C2: Forecaster protocol (Track A defines, Track B calls)."""

    name: str
    version: str

    def fit(self, panel: pd.DataFrame, train_end: date) -> "Forecaster": ...

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame: ...

    def save(self, uri: str) -> None: ...

    @classmethod
    def load(cls, uri: str) -> "Forecaster": ...


def validate_forecast_frame(df: pd.DataFrame) -> None:
    """Validate a C3 forecast DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise ContractError(f"Expected pandas DataFrame, got {type(df).__name__}")

    missing = [col for col in FORECAST_COLUMNS if col not in df.columns]
    if missing:
        raise ContractError(f"Forecast frame missing required columns: {missing}")

    if df.empty:
        raise ContractError("Forecast frame must not be empty")

    for col in NON_NULL_FORECAST_COLUMNS:
        if df[col].isna().any():
            raise ContractError(f"Forecast frame column '{col}' contains null values")

    steps = df["horizon_step"]
    if ((steps < 1) | (steps > HORIZON)).any():
        raise ContractError(
            f"horizon_step must be within [1, {HORIZON}]"
        )

    q10 = df["q10"]
    q50 = df["q50"]
    q90 = df["q90"]

    if (q10 < 0).any() or (q50 < 0).any() or (q90 < 0).any():
        raise ContractError("Forecast quantiles (q10, q50, q90) must be >= 0")

    if ((q10 > q50) | (q50 > q90)).any():
        raise ContractError("Quantile crossing detected: expected q10 <= q50 <= q90")


@dataclass
class LatestPointer:
    """C3: predictions/LATEST.json pointer."""

    run_id: str
    model_version: str
    cutoff: str
    horizon: int
    created_at: str
    forecasts_uri: str
    explanations_uri: str | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LatestPointer":
        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if schema_version != SCHEMA_VERSION:
            raise ContractError(
                f"Unsupported LatestPointer schema_version: {schema_version}"
            )
        try:
            obj = cls(
                schema_version=schema_version,
                run_id=str(data["run_id"]),
                model_version=str(data["model_version"]),
                cutoff=str(data["cutoff"]),
                horizon=int(data["horizon"]),
                created_at=str(data["created_at"]),
                forecasts_uri=str(data["forecasts_uri"]),
                explanations_uri=data.get("explanations_uri"),
            )
        except KeyError as exc:
            raise ContractError(f"Missing field in LatestPointer: {exc}") from exc
        validate_latest_pointer(obj)
        return obj


def validate_latest_pointer(pointer: LatestPointer) -> None:
    """Validate a C3 LatestPointer."""
    if pointer.schema_version != SCHEMA_VERSION:
        raise ContractError(
            f"Unsupported LatestPointer schema_version: {pointer.schema_version}"
        )
    if not pointer.run_id:
        raise ContractError("LatestPointer.run_id must be non-empty")
    if not pointer.model_version:
        raise ContractError("LatestPointer.model_version must be non-empty")
    if not pointer.cutoff:
        raise ContractError("LatestPointer.cutoff must be non-empty")
    if pointer.horizon < 1 or pointer.horizon > HORIZON:
        raise ContractError(f"LatestPointer.horizon must be within [1, {HORIZON}]")
    if not pointer.forecasts_uri:
        raise ContractError("LatestPointer.forecasts_uri must be non-empty")
