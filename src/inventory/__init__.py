"""Probabilistic inventory optimization engine (B4.5)."""

from src.inventory.inventory_engine import (
    InventoryParams,
    compute_recommendations,
    load_inventory_params,
)

__all__ = [
    "InventoryParams",
    "compute_recommendations",
    "load_inventory_params",
]
