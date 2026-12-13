"""C5 (Errors frame) contract: schema v2 and backward-compatible validator."""

from __future__ import annotations

import pandas as pd

from src.contracts import ContractError
from src.contracts.forecasting import FORECAST_COLUMNS, validate_forecast_frame

SCHEMA_VERSION = 3

# Note: `wql` is kept for v1 backward compatibility (deprecated in favor of abs_y/pinball_mean).
ERROR_EXTRA_COLUMNS: tuple[str, ...] = ("y", "wql", "ae", "covered_80")
ERROR_V2_COLUMNS: tuple[str, ...] = ("abs_y", "pinball_mean", "smape_term")
ERROR_V3_COLUMNS: tuple[str, ...] = ("dataset_id", "weight")
ERROR_COLUMNS: tuple[str, ...] = FORECAST_COLUMNS + ERROR_EXTRA_COLUMNS
ERROR_COLUMNS_V2: tuple[str, ...] = ERROR_COLUMNS + ERROR_V2_COLUMNS
ERROR_COLUMNS_V3: tuple[str, ...] = ERROR_COLUMNS_V2 + ERROR_V3_COLUMNS


def validate_errors_frame(df: pd.DataFrame) -> None:
    """Validate a C5 errors DataFrame (v1 or v2), raising ContractError on any violation."""
    validate_forecast_frame(df)

    missing = [col for col in ERROR_EXTRA_COLUMNS if col not in df.columns]
    if missing:
        raise ContractError(f"Errors frame is missing required columns: {missing}")

    for col in ("y", "wql", "ae"):
        if not pd.api.types.is_numeric_dtype(df[col].dtype):
            raise ContractError(f"Column '{col}' must be numeric, got {df[col].dtype}.")
        if df[col].isna().any():
            raise ContractError(f"Column '{col}' must not contain nulls.")

    if (df["y"] < 0).any():
        raise ContractError("Column 'y' must be >= 0.")
    if (df["wql"] < 0).any():
        raise ContractError("Column 'wql' must be >= 0.")
    if (df["ae"] < 0).any():
        raise ContractError("Column 'ae' must be >= 0.")

    if not pd.api.types.is_bool_dtype(df["covered_80"].dtype):
        raise ContractError(
            f"Column 'covered_80' must be bool dtype, got {df['covered_80'].dtype}."
        )

    # Validate optional v2 columns when present
    for col in ERROR_V2_COLUMNS:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col].dtype):
                raise ContractError(f"Column '{col}' must be numeric, got {df[col].dtype}.")
            if df[col].isna().any():
                raise ContractError(f"Column '{col}' must not contain nulls.")
            if (df[col] < 0).any():
                raise ContractError(f"Column '{col}' must be >= 0.")

    if "weight" in df.columns:
        if not pd.api.types.is_numeric_dtype(df["weight"].dtype):
            raise ContractError(f"Column 'weight' must be numeric, got {df['weight'].dtype}.")
        if df["weight"].isna().any() or (df["weight"] <= 0).any():
            raise ContractError("Column 'weight' must be non-null and > 0.")
