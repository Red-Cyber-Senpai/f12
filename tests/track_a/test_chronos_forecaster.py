"""Tests for ChronosBoltForecaster (A1.3)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contracts.forecasting import Forecaster, validate_forecast_frame

try:
    from src.forecasting.chronos_forecaster import ChronosBoltForecaster
except ImportError:
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "chronos_forecaster",
        Path(__file__).resolve().parents[2] / "src" / "forecasting" / "chronos_forecaster.py",
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    ChronosBoltForecaster = _mod.ChronosBoltForecaster


def _make_synthetic_panel(n_series: int = 4, n_days: int = 60) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(42)
    rows = []
    for s_idx in range(n_series):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(n_days):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + timedelta(days=d_idx),
                    "sales": float(50.0 + 10.0 * np.sin(d_idx / 7.0) + rng.normal(0, 2.0)),
                }
            )
    return pd.DataFrame(rows)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    model = ChronosBoltForecaster(batch_size=32)
    assert isinstance(model, ChronosBoltForecaster)
    assert model.name == "chronos_bolt"
    assert model.fit(pd.DataFrame(), date(2017, 2, 1)) is model

    if not hasattr(model, "save"):
        pytest.skip("BaseForecaster.save (A0.4) not merged in this worktree")

    assert isinstance(model, Forecaster)
    save_dir = tmp_path / "chronos_bolt_model"
    model.save(str(save_dir))
    loaded = ChronosBoltForecaster.load(str(save_dir))
    assert isinstance(loaded, ChronosBoltForecaster)
    assert loaded.batch_size == 32
    assert loaded.model_id == "amazon/chronos-bolt-small"


@pytest.mark.ml
def test_chronos_bolt_predict_valid_and_no_leakage() -> None:
    panel = _make_synthetic_panel(n_series=4, n_days=60)
    cutoff = date(2017, 2, 10)  # 41 days <= cutoff, 19 days > cutoff

    model = ChronosBoltForecaster(batch_size=2)
    preds = model.predict(panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 4 * 28

    # Mutate post-cutoff values and verify predictions are identical (no leakage)
    mutated = panel.copy()
    mutated.loc[pd.to_datetime(mutated["date"]) > pd.Timestamp(cutoff), "sales"] = 99999.0
    preds_mutated = model.predict(mutated, cutoff=cutoff, horizon=28)
    pd.testing.assert_frame_equal(preds, preds_mutated)
