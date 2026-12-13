"""Shared contract primitives and Track B/A exports."""

from __future__ import annotations


class ContractError(ValueError):
    """Raised when a contract invariant is violated."""


HORIZON: int = 28
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
SIGNAL_SOURCES: tuple[str, ...] = (
    "calendar",
    "promotion",
    "macro_oil",
    "macro_econ",
    "markdown",
    "store_traffic",
    "weather",
    "search_trends",
    "static",
    "lag_history",
    "foundation_model",
)

__all__ = [
    "ContractError",
    "HORIZON",
    "QUANTILES",
    "SIGNAL_SOURCES",
]
