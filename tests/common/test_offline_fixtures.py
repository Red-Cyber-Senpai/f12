"""Tests for offline synthetic fixtures under F12_OFFLINE=1 (B0.5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.common import storage
from src.contracts.adaptation import (
    AdaptationDecision,
    DriftReport,
    validate_adaptation_decision,
    validate_drift_report,
)
from src.contracts.errors import validate_errors_frame
from src.contracts.explain import (
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import (
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.contracts.panel import validate_panel
from src.contracts.registry import Registry, validate_registry


def test_offline_fixtures_validate_all_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")

    # C1 Panel
    panel_df = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))
    panel_meta = storage.read_json("f12://processed/panel/v1/panel_meta.json")
    validate_panel(panel_df, meta=panel_meta)

    # C4 Registry
    reg_dict = storage.read_json("f12://registry/model_registry.json")
    validate_registry(Registry.from_dict(reg_dict))

    # C3 Forecasts + LATEST.json
    latest_dict = storage.read_json("f12://predictions/LATEST.json")
    latest = LatestPointer.from_dict(latest_dict)
    validate_latest_pointer(latest)
    forecasts_df = pd.read_parquet(storage.resolve(latest.forecasts_uri))
    validate_forecast_frame(forecasts_df)

    # C5 Errors
    errors_df = pd.read_parquet(storage.resolve("f12://monitoring/errors/2017-07-18.parquet"))
    validate_errors_frame(errors_df)

    # C6 Drift report & AdaptationDecision
    drift_dict = storage.read_json("f12://monitoring/drift/2016-04-24.json")
    validate_drift_report(DriftReport.from_dict(drift_dict))

    decisions_path = storage.resolve("f12://registry/decisions.jsonl")
    lines = [ln for ln in decisions_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    for ln in lines:
        validate_adaptation_decision(AdaptationDecision.from_dict(json.loads(ln)))

    # C7 Local & Global Explanations
    local_exp = pd.read_parquet(storage.resolve(f"{latest.explanations_uri}local.parquet"))
    validate_local_explanations(local_exp, forecasts=forecasts_df)
    global_exp = storage.read_json(f"{latest.explanations_uri}global.json")
    validate_global_explanations(global_exp)

    # Lightweight check (< 5 MB) and no torch imported
    fixtures_root = storage.data_root()
    total_bytes = sum(p.stat().st_size for p in Path(fixtures_root).rglob("*") if p.is_file())
    assert total_bytes < 5 * 1024 * 1024
    assert "torch" not in sys.modules
