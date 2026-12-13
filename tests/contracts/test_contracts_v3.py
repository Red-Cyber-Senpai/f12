"""Tests for v3 contract lock D1-D5 and backward compatibility (B6.0)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.contracts import ContractError, SIGNAL_SOURCES
from src.contracts.api import (
    DatasetSpecItem,
    DatasetsResponse,
    LevelErrorItem,
    MonitoringErrorsByLevelResponse,
    MonitoringErrorsByTierResponse,
    TierErrorItem,
)
from src.contracts.dataset import (
    errors_dir_uri,
    get_spec,
    list_specs,
    panel_uri,
    predictions_latest_uri,
    resolve_dataset_uri,
)
from src.contracts.errors import validate_errors_frame
from src.contracts.panel import BACKTEST_CUTOFFS_EXT, HOLDOUT_CUTOFF, validate_panel
from src.contracts.registry import ModelRecord


def test_d1_dataset_specs_and_favorita_parity() -> None:
    specs = list_specs()
    assert [s.dataset_id for s in specs] == ["favorita", "walmart", "m5_subset"]

    fav = get_spec("favorita")
    assert fav.freq == "D"
    assert fav.horizon == 28
    assert fav.season_length == 7
    assert fav.backtest_cutoffs == tuple(BACKTEST_CUTOFFS_EXT)
    assert fav.holdout_cutoff == HOLDOUT_CUTOFF
    assert fav.closed_day_col == "is_closed_future"

    wal = get_spec("walmart")
    assert wal.freq == "W-FRI"
    assert wal.horizon == 13
    assert wal.season_length == 52
    assert wal.holdout_cutoff == date(2012, 7, 27)
    assert wal.primary_metric_weights_col == "weight"

    with pytest.raises(ContractError):
        get_spec("unknown_ds")


def test_d2_signal_sources_and_walmart_offline_fixture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "macro_econ" in SIGNAL_SOURCES
    assert "markdown" in SIGNAL_SOURCES

    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    w_df = pd.read_parquet(storage.resolve("f12://processed/panel/walmart/v1/panel.parquet"))
    w_meta = storage.read_json("f12://processed/panel/walmart/v1/panel_meta.json")
    validate_panel(w_df, meta=w_meta, spec=get_spec("walmart"))


def test_d3_per_dataset_uris_and_favorita_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert panel_uri("walmart", "v1") == "f12://processed/panel/walmart/v1/panel.parquet"
    assert predictions_latest_uri("walmart") == "f12://predictions/walmart/LATEST.json"
    assert errors_dir_uri("walmart") == "f12://monitoring/errors/walmart/"

    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    resolved = resolve_dataset_uri(
        "favorita",
        predictions_latest_uri("favorita"),
        "f12://predictions/LATEST.json",
    )
    assert resolved == "f12://predictions/LATEST.json"


def test_d4_errors_v3_and_registry_dataset_id() -> None:
    df = pd.DataFrame(
        {
            "series_id": ["1__1"],
            "cutoff": [date(2012, 7, 27)],
            "date": [date(2012, 8, 3)],
            "horizon_step": np.array([1], dtype="int16"),
            "model_name": ["lgbm"],
            "model_version": ["lgbm-1"],
            "q10": np.array([10.0], dtype="float32"),
            "q50": np.array([12.0], dtype="float32"),
            "q90": np.array([14.0], dtype="float32"),
            "mean": np.array([12.0], dtype="float32"),
            "y": np.array([11.0], dtype="float32"),
            "wql": np.array([0.05], dtype="float32"),
            "ae": np.array([1.0], dtype="float32"),
            "covered_80": np.array([True], dtype="bool"),
            "dataset_id": ["walmart"],
            "weight": np.array([5.0], dtype="float32"),
        }
    )
    validate_errors_frame(df)

    bad = df.copy()
    bad["weight"] = np.array([0.0], dtype="float32")
    with pytest.raises(ContractError, match="weight"):
        validate_errors_frame(bad)

    rec = ModelRecord.from_dict(
        {
            "version": "wal-1",
            "model_type": "lgbm",
            "artifact_uri": "f12://models/lgbm/wal-1/",
            "panel_version": "v1",
            "train_end": "2012-07-27",
            "status": "champion",
            "created_at": "2012-08-01T00:00:00Z",
            "dataset_id": "walmart",
        }
    )
    assert rec.dataset_id == "walmart"
    assert rec.to_dict()["dataset_id"] == "walmart"


def test_d5_api_v3_models() -> None:
    ds = DatasetsResponse(
        datasets=[
            DatasetSpecItem(
                dataset_id="walmart",
                freq="W-FRI",
                horizon=13,
                season_length=52,
                holdout_cutoff="2012-07-27",
            )
        ]
    )
    assert ds.datasets[0].horizon == 13

    by_tier = MonitoringErrorsByTierResponse(
        as_of="2017-07-18",
        tiers=[TierErrorItem(tier="high", n_series=10, wql=0.04, wape=0.05, smape=0.06, coverage_80=0.8)],
    )
    assert by_tier.tiers[0].tier == "high"

    by_level = MonitoringErrorsByLevelResponse(
        as_of="2017-07-18",
        levels=[LevelErrorItem(level="store", wql=0.03, wape=0.04, coverage_80=0.81)],
    )
    assert by_level.levels[0].level == "store"
