"""Lightweight forecasting package exports (no heavy model imports at load time)."""

from src.forecasting.base import BaseForecaster, Forecaster
from src.forecasting.factory import build_forecaster, load_forecaster

__all__ = [
    "Forecaster",
    "BaseForecaster",
    "build_forecaster",
    "load_forecaster",
]
