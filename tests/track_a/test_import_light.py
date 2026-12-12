"""Tests for lightweight forecasting imports and BaseForecaster / factory."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd
import pytest

from src.contracts.forecasting import HORIZON
from src.forecasting import BaseForecaster, Forecaster, build_forecaster, load_forecaster
from src.forecasting.base import MANIFEST_FILENAME, MODEL_FILENAME


class DummyForecaster(BaseForecaster):
    """Minimal C2 Forecaster for testing BaseForecaster save/load."""

    name = "dummy"
    version = "1.0.0"

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias

    def fit(self, panel: pd.DataFrame, train_end: date) -> "DummyForecaster":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        return pd.DataFrame()


def test_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.forecasting, src.forecasting.factory; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_base_forecaster_save_load_roundtrip(tmp_path: Path) -> None:
    model = DummyForecaster(bias=3.5)
    assert isinstance(model, Forecaster)

    save_dir = tmp_path / "dummy_model"
    model.save(str(save_dir))

    assert (save_dir / MODEL_FILENAME).exists()
    manifest_path = save_dir / MANIFEST_FILENAME
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_name"] == "dummy"
    assert manifest["version"] == "1.0.0"
    assert manifest["schema_version"] == 1
    assert manifest["class_path"].endswith("DummyForecaster")

    loaded = DummyForecaster.load(str(save_dir))
    assert isinstance(loaded, DummyForecaster)
    assert loaded.bias == 3.5

    loaded_via_factory = load_forecaster(str(save_dir))
    assert isinstance(loaded_via_factory, DummyForecaster)
    assert loaded_via_factory.bias == 3.5


def test_build_forecaster_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown forecaster"):
        build_forecaster("nonexistent_model")


@pytest.mark.parametrize(
    "module_name",
    ["src.forecasting", "src.adaptation", "src.registry", "src.explainability"],
)
def test_track_a_packages_import_light_no_heavy_ml(module_name: str) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys, {module_name}; "
                "heavy = {'torch', 'timesfm', 'chronos'} & set(sys.modules); "
                "assert not heavy, f'Unexpected heavy imports: {heavy}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
