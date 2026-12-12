"""C7 (Explanations) contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

try:
    from src.contracts import ContractError, HORIZON, SIGNAL_SOURCES
except ImportError:
    class ContractError(ValueError):
        """Raised when a contract invariant is violated."""

    HORIZON = 28
    SIGNAL_SOURCES = (
        "calendar",
        "promotion",
        "macro_oil",
        "store_traffic",
        "weather",
        "search_trends",
        "static",
        "lag_history",
        "foundation_model",
    )

SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (1, 2)
EXPLANATION_KINDS: tuple[str, ...] = ("additive", "saliency")

EXPLANATION_COMPONENTS: tuple[str, ...] = (
    "foundation_model",
    "adapter",
    "lgbm",
    "ensemble",
)

LOCAL_EXPLANATION_COLUMNS: tuple[str, ...] = (
    "series_id",
    "cutoff",
    "date",
    "horizon_step",
    "model_version",
    "component",
    "feature",
    "feature_value",
    "contribution",
    "signal_source",
    "base_value",
)

NON_NULL_LOCAL_EXPLANATION_COLUMNS: tuple[str, ...] = (
    "series_id",
    "cutoff",
    "date",
    "horizon_step",
    "model_version",
    "component",
    "feature",
    "contribution",
    "signal_source",
    "base_value",
)

ADDITIVITY_REL_TOL = 0.001  # 0.1% relative tolerance


def validate_local_explanations(
    df: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
) -> None:
    """Validate C7 local explanations DataFrame and optional additivity against C3 forecasts."""
    if not isinstance(df, pd.DataFrame):
        raise ContractError(f"Expected pandas DataFrame, got {type(df).__name__}")

    missing = [col for col in LOCAL_EXPLANATION_COLUMNS if col not in df.columns]
    if missing:
        raise ContractError(f"Local explanations missing required columns: {missing}")

    if df.empty:
        raise ContractError("Local explanations DataFrame must not be empty")

    for col in NON_NULL_LOCAL_EXPLANATION_COLUMNS:
        if df[col].isna().any():
            raise ContractError(
                f"Local explanations column '{col}' contains null values"
            )

    steps = df["horizon_step"]
    if "kind" in df.columns:
        non_sal = steps[df["kind"] != "saliency"]
        sal = steps[df["kind"] == "saliency"]
        if ((non_sal < 1) | (non_sal > HORIZON)).any() or ((sal < 0) | (sal > HORIZON)).any():
            raise ContractError(f"horizon_step must be within [1, {HORIZON}] (0 allowed for saliency)")
    elif ((steps < 1) | (steps > HORIZON)).any():
        raise ContractError(f"horizon_step must be within [1, {HORIZON}]")

    invalid_components = set(df["component"].unique()) - set(EXPLANATION_COMPONENTS)
    if invalid_components:
        raise ContractError(
            f"Invalid explanation components: {sorted(invalid_components)}"
        )

    invalid_sources = set(df["signal_source"].unique()) - set(SIGNAL_SOURCES)
    if invalid_sources:
        raise ContractError(
            f"Invalid signal_source values: {sorted(invalid_sources)}"
        )

    if "kind" in df.columns:
        bad_kinds = set(df["kind"].dropna().astype(str).unique()) - set(EXPLANATION_KINDS)
        if bad_kinds:
            raise ContractError(f"Unsupported explanation kind(s): {sorted(bad_kinds)}")
        additive_df = df[df["kind"] == "additive"]
    else:
        additive_df = df

    if not additive_df.empty:
        base_nunique = additive_df.groupby(["series_id", "date"], sort=False)["base_value"].nunique()
        if (base_nunique > 1).any():
            raise ContractError(
                "base_value must be identical across all rows of each (series_id, date)"
            )

    if forecasts is not None and not additive_df.empty:
        agg = (
            additive_df.groupby(["series_id", "date"], as_index=False)
            .agg(base_value=("base_value", "first"), contrib_sum=("contribution", "sum"))
        )
        agg["reconstructed_q50"] = agg["base_value"] + agg["contrib_sum"]

        merged = agg.merge(
            forecasts[["series_id", "date", "q50"]],
            on=["series_id", "date"],
            how="inner",
        )
        if len(merged) != len(agg):
            raise ContractError(
                "Local explanations contain (series_id, date) pairs missing from forecasts"
            )

        diff = (merged["reconstructed_q50"] - merged["q50"]).abs()
        denom = merged["q50"].abs().clip(lower=1e-6)
        rel_err = diff / denom
        if (rel_err > ADDITIVITY_REL_TOL).any():
            max_err = float(rel_err.max())
            raise ContractError(
                f"Additivity invariant violated: max relative error {max_err:.6f} > {ADDITIVITY_REL_TOL}"
            )


@dataclass
class GlobalExplanation:
    """C7: explanations/{run_id}/global.json."""

    model_version: str
    method: str
    by_feature: list[dict[str, Any]] = field(default_factory=list)
    by_source: list[dict[str, Any]] = field(default_factory=list)
    attribution_space: str = "unit"
    saliency_by_context_week: list[float] | dict[str, float] | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "method": self.method,
            "by_feature": self.by_feature,
            "by_source": self.by_source,
        }
        if self.schema_version >= 2 or self.attribution_space != "unit" or self.saliency_by_context_week is not None:
            out["attribution_space"] = self.attribution_space
            out["saliency_by_context_week"] = self.saliency_by_context_week
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GlobalExplanation":
        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ContractError(
                f"Unsupported GlobalExplanation schema_version: {schema_version}"
            )
        try:
            obj = cls(
                schema_version=schema_version,
                model_version=str(data["model_version"]),
                method=str(data["method"]),
                by_feature=list(data.get("by_feature", [])),
                by_source=list(data.get("by_source", [])),
                attribution_space=str(data.get("attribution_space", "unit")),
                saliency_by_context_week=data.get("saliency_by_context_week"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"Invalid GlobalExplanation: {exc}") from exc
        validate_global_explanations(obj)
        return obj


def validate_global_explanations(data: GlobalExplanation | dict[str, Any]) -> None:
    """Validate a C7 global.json payload or GlobalExplanation instance."""
    if isinstance(data, GlobalExplanation):
        payload = data.to_dict()
    elif isinstance(data, dict):
        payload = data
    else:
        raise ContractError(
            f"Expected GlobalExplanation or dict, got {type(data).__name__}"
        )

    if payload.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractError(
            f"Unsupported GlobalExplanation schema_version: {payload.get('schema_version')}"
        )
    if not payload.get("model_version"):
        raise ContractError("GlobalExplanation.model_version must be non-empty")
    if not payload.get("method"):
        raise ContractError("GlobalExplanation.method must be non-empty")

    for entry in payload.get("by_feature", []):
        if not entry.get("feature"):
            raise ContractError("GlobalExplanation.by_feature entry missing 'feature'")
        src = entry.get("signal_source")
        if src not in SIGNAL_SOURCES:
            raise ContractError(
                f"Invalid signal_source '{src}' in by_feature"
            )
        if float(entry["mean_abs_contribution"]) < 0.0:
            raise ContractError(
                "GlobalExplanation.by_feature mean_abs_contribution must be >= 0"
            )

    for entry in payload.get("by_source", []):
        src = entry.get("signal_source")
        if src not in SIGNAL_SOURCES:
            raise ContractError(
                f"Invalid signal_source '{src}' in by_source"
            )
        share = float(entry["share"])
        if not (0.0 <= share <= 1.0):
            raise ContractError(
                f"GlobalExplanation.by_source share must be in [0, 1], got {share}"
            )
