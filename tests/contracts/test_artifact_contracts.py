"""Artifact contract tests (B2.7) validating C1, C3, C4, C5, C6, C7 on active f12:// store."""

from __future__ import annotations

import json
import os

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
from src.contracts.pipeline import validate_pipeline_manifest
from src.contracts.registry import Registry, validate_registry


@pytest.fixture(autouse=True)
def _default_offline_if_unmounted(monkeypatch: pytest.MonkeyPatch) -> None:
    if not os.environ.get("F12_DATA_ROOT") and not os.environ.get("F12_OFFLINE"):
        monkeypatch.setenv("F12_OFFLINE", "1")


def test_artifact_contracts_c1_to_c7() -> None:
    strict = os.environ.get("F12_STRICT_ARTIFACTS", "0") == "1"
    root = storage.data_root()

    # C1 Panel
    if storage.exists("f12://processed/panel/v1/panel.parquet"):
        panel_df = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))
        meta = (
            storage.read_json("f12://processed/panel/v1/panel_meta.json")
            if storage.exists("f12://processed/panel/v1/panel_meta.json")
            else None
        )
        validate_panel(panel_df, meta=meta)
    elif strict:
        pytest.fail("Missing C1 panel.parquet")

    # C4 Registry
    if storage.exists("f12://registry/model_registry.json"):
        reg = Registry.from_dict(storage.read_json("f12://registry/model_registry.json"))
        validate_registry(reg)
    elif strict:
        pytest.fail("Missing C4 model_registry.json")

    # C3 Forecasts & C7 Explanations
    forecasts_df: pd.DataFrame | None = None
    if storage.exists("f12://predictions/LATEST.json"):
        latest = LatestPointer.from_dict(storage.read_json("f12://predictions/LATEST.json"))
        validate_latest_pointer(latest)
        forecasts_df = pd.read_parquet(storage.resolve(latest.forecasts_uri))
        validate_forecast_frame(forecasts_df)

        if latest.explanations_uri:
            local_uri = f"{latest.explanations_uri.rstrip('/')}/local.parquet"
            global_uri = f"{latest.explanations_uri.rstrip('/')}/global.json"
            if storage.exists(local_uri):
                local_exp = pd.read_parquet(storage.resolve(local_uri))
                validate_local_explanations(local_exp, forecasts=forecasts_df)
            if storage.exists(global_uri):
                validate_global_explanations(storage.read_json(global_uri))
    elif strict:
        pytest.fail("Missing C3 LATEST.json")

    # C5 Errors
    err_files = sorted((root / "monitoring" / "errors").glob("*.parquet"))
    if err_files:
        validate_errors_frame(pd.read_parquet(err_files[-1]))
    elif strict:
        pytest.fail("Missing C5 errors parquet")

    # C6 Drift & Decisions
    drift_files = sorted((root / "monitoring" / "drift").glob("*.json"))
    if drift_files:
        validate_drift_report(DriftReport.from_dict(json.loads(drift_files[-1].read_text(encoding="utf-8"))))
    elif strict:
        pytest.fail("Missing C6 drift report")

    if storage.exists("f12://registry/decisions.jsonl"):
        lines = [
            ln
            for ln in storage.resolve("f12://registry/decisions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        for ln in lines:
            validate_adaptation_decision(AdaptationDecision.from_dict(json.loads(ln)))

    # D6 Pipeline manifest
    if storage.exists("f12://monitoring/pipeline/last_run.json"):
        validate_pipeline_manifest(storage.read_json("f12://monitoring/pipeline/last_run.json"))
