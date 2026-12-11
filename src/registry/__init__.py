"""C4 Model Registry package."""

from src.registry.registry import (
    REGISTRY_URI,
    get_champion,
    get_model,
    load_registry,
    promote,
    register,
    rollback,
)

__all__ = [
    "REGISTRY_URI",
    "get_champion",
    "get_model",
    "load_registry",
    "promote",
    "register",
    "rollback",
]
