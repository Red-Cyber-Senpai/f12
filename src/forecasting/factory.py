"""Lazy-import factory for C2 Forecaster implementations."""

from __future__ import annotations

import importlib
import json
from typing import Any

from src.contracts.forecasting import Forecaster
from src.forecasting.base import MANIFEST_FILENAME, resolve_uri

KNOWN_FORECASTERS: tuple[str, ...] = (
    "seasonal_naive",
    "lgbm_quantile",
    "chronos_bolt",
    "chronos_ft",
    "timesfm",
    "timesfm_cov",
    "ensemble",
)


def build_forecaster(name: str, **kwargs: Any) -> Forecaster:
    """Instantiate a forecaster by name using lazy imports."""
    if name == "seasonal_naive":
        from src.forecasting.seasonal_naive import SeasonalNaiveForecaster

        return SeasonalNaiveForecaster(**kwargs)
    if name == "lgbm_quantile":
        from src.forecasting.lgbm_quantile_forecaster import LGBMQuantileForecaster

        return LGBMQuantileForecaster(**kwargs)
    if name == "chronos_bolt":
        from src.forecasting.chronos_forecaster import ChronosForecaster

        return ChronosForecaster(**kwargs)
    if name == "chronos_ft":
        from src.training.chronos_finetune import ChronosFineTunedForecaster

        return ChronosFineTunedForecaster(**kwargs)
    if name == "timesfm":
        from src.forecasting.timesfm_forecaster import TimesFMForecaster

        return TimesFMForecaster(**kwargs)
    if name == "timesfm_cov":
        from src.forecasting.timesfm_forecaster import TimesFMForecaster

        return TimesFMForecaster(use_covariates=True, **kwargs)
    if name == "ensemble":
        from src.forecasting.ensemble_router import EnsembleRouter

        return EnsembleRouter(**kwargs)

    raise ValueError(
        f"Unknown forecaster '{name}'. Expected one of {KNOWN_FORECASTERS}."
    )


def load_forecaster(uri: str) -> Forecaster:
    """Load a saved forecaster by reading manifest.json and lazily importing its class."""
    target_dir = resolve_uri(uri)
    manifest_path = target_dir / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    class_path = manifest["class_path"]
    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls.load(uri)


__all__ = ["KNOWN_FORECASTERS", "build_forecaster", "load_forecaster"]
