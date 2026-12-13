"""Dataset builder registry (B6.5)."""

from __future__ import annotations

from typing import Any, Callable

from src.data.datasets import favorita, walmart

_BUILDERS: dict[str, dict[str, Callable[..., Any]]] = {
    "favorita": {
        "build": favorita.build_panel,
        "publish": favorita.publish_panel,
    },
    "walmart": {
        "build": walmart.build_walmart_panel,
        "publish": walmart.publish_walmart_panel,
    },
}


def get_dataset_builder(dataset_id: str) -> dict[str, Callable[..., Any]]:
    """Return {'build': ..., 'publish': ...} for dataset_id."""
    if dataset_id not in _BUILDERS:
        raise ValueError(f"Unknown dataset_id '{dataset_id}'; expected {sorted(_BUILDERS)}")
    return _BUILDERS[dataset_id]


def list_dataset_builders() -> list[str]:
    """Return supported dataset builder IDs."""
    return sorted(_BUILDERS.keys())
