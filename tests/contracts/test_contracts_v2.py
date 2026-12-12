"""Tests for v2 contract lock D1-D7 and v1 backward compatibility (B4.0)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.contracts.adaptation import (
    AdaptationDecision,
    DriftReport,
    validate_adaptation_decision,
    validate_drift_report,
)
from src.contracts.api import (
    AdaptationEventItem,
    ExplainResponse,
    HealthResponse,
    InventoryRecommendationItem,
    InventoryRecommendationsResponse,
    InventorySummaryResponse,
    MonitoringErrorsResponse,
    SeriesErrorItem,
)
from src.contracts.errors import validate_errors_frame
from src.contracts.explain import GlobalExplanation, validate_local_explanations
from src.contracts.panel import BACKTEST_CUTOFFS, BACKTEST_CUTOFFS_EXT, validate_panel
from src.contracts.pipeline import PipelineManifest, PipelineStage, validate_pipeline_manifest
from src.contracts.registry import ModelRecord


def test_d1_errors_v1_and_v2_compatibility() -> None:
    base = pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"],
            "cutoff": [date(2017, 1, 31)],
            "date": [date(2017, 2, 1)],
            "horizon_step": np.array([1], dtype="int16"),
            "model_name": ["lgbm_quantile"],
            "model_version": ["lgbm-v1"],
            "q10": np.array([8.0], dtype="float32"),
            "q50": np.array([10.0], dtype="float32"),
            "q90": np.array([12.0], dtype="float32"),
            "mean": np.array([10.0], dtype="float32"),
            "y": np.array([11.0], dtype="float32"),
            "wql": np.array([0.05], dtype="float32"),
            "ae": np.array([1.0], dtype="float32"),
            "covered_80": np.array([True], dtype="bool"),
        }
    )
    validate_errors_frame(base)  # v1 passes

    v2 = base.copy()
    v2["abs_y"] = np.array([11.0], dtype="float32")
    v2["pinball_mean"] = np.array([0.5], dtype="float32")
    v2["smape_term"] = np.array([0.1], dtype="float32")
    validate_errors_frame(v2)  # v2 passes


def test_d2_adaptation_v1_and_v2() -> None:
    v1_drift = DriftReport.from_dict(
        {
            "schema_version": 1,
            "as_of": "2016-04-24",
            "model_version": "ens-1",
            "share_series_drifting": 0.1,
            "trigger": False,
            "trigger_reason": "ok",
        }
    )
    assert v1_drift.shock_class == "none"
    assert v1_drift.persistence_windows == 0

    v2_dec = AdaptationDecision.from_dict(
        {
            "schema_version": 2,
            "decision_id": "dec-2",
            "as_of": "2016-04-24",
            "trigger": "drift",
            "strategy": "adapter_refit",
            "incumbent_version": "ens-1",
            "candidate_version": "ens-2",
            "incumbent_metrics": {"wql": 0.2},
            "candidate_metrics": {"wql": 0.18},
            "gate": {"min_wql_gain": 0.01},
            "promoted": True,
            "reason": "ok",
            "dry_run": False,
            "duration_s": 5.0,
            "tier": 2,
            "action": "adapter_refit",
            "rollback_of": None,
            "post_promotion_check": {"windows": 2, "shadow_wql_delta": -0.02, "rolled_back": False},
        }
    )
    validate_adaptation_decision(v2_dec)


def test_d3_explain_kind_filtered_additivity() -> None:
    forecasts = pd.DataFrame(
        {
            "series_id": ["1__GROCERY I"],
            "cutoff": [date(2017, 7, 18)],
            "date": [date(2017, 7, 19)],
            "horizon_step": np.array([1], dtype="int16"),
            "model_name": ["ensemble"],
            "model_version": ["ens-1"],
            "q10": np.array([8.0], dtype="float32"),
            "q50": np.array([10.0], dtype="float32"),
            "q90": np.array([12.0], dtype="float32"),
            "mean": np.array([10.0], dtype="float32"),
        }
    )
    local_exp = pd.DataFrame(
        {
            "series_id": ["1__GROCERY I", "1__GROCERY I"],
            "cutoff": [date(2017, 7, 18), date(2017, 7, 18)],
            "date": [date(2017, 7, 19), date(2017, 7, 19)],
            "horizon_step": np.array([1, 0], dtype="int16"),
            "model_version": ["ens-1", "ens-1"],
            "component": ["ensemble", "foundation_model"],
            "feature": ["lag_7", "context_week_-1"],
            "feature_value": np.array([10.0, 0.0], dtype="float32"),
            "contribution": np.array([3.0, 99.0], dtype="float32"),
            "signal_source": ["lag_history", "foundation_model"],
            "base_value": np.array([7.0, 0.0], dtype="float32"),
            "kind": ["additive", "saliency"],
        }
    )
    validate_local_explanations(local_exp, forecasts=forecasts)

    g = GlobalExplanation.from_dict(
        {
            "schema_version": 2,
            "model_version": "ens-1",
            "method": "tree_shap+fm_decomposition",
            "attribution_space": "unit",
            "saliency_by_context_week": [0.1] * 8,
        }
    )
    assert g.attribution_space == "unit"


def test_d4_panel_cutoffs_ext() -> None:
    assert len(BACKTEST_CUTOFFS) == 6
    assert len(BACKTEST_CUTOFFS_EXT) == 12
    for i in range(1, len(BACKTEST_CUTOFFS_EXT)):
        assert (BACKTEST_CUTOFFS_EXT[i] - BACKTEST_CUTOFFS_EXT[i - 1]).days == 28


def test_d5_registry_config_hash() -> None:
    rec = ModelRecord.from_dict(
        {
            "version": "ens-1",
            "model_type": "ensemble",
            "artifact_uri": "f12://models/ensemble/ens-1/",
            "panel_version": "v1",
            "train_end": "2017-06-20",
            "status": "champion",
            "created_at": "2017-07-18T00:00:00Z",
            "metrics": {"wql": 0.1, "wape": 0.12, "smape": 0.14},
            "config_hash": "abc123",
        }
    )
    assert rec.config_hash == "abc123"


def test_d6_pipeline_manifest() -> None:
    m = PipelineManifest(
        run_id="run-1",
        started_at="2026-12-12T00:00:00Z",
        finished_at="2026-12-12T00:01:00Z",
        ok=True,
        stages=[PipelineStage(name="panel", status="ok", returncode=0, duration_s=1.0, retries=0)],
    )
    validate_pipeline_manifest(m)


def test_d7_api_v2_models() -> None:
    assert HealthResponse(status="ok", storage_ok=True, pipeline={"ok": True}).pipeline == {"ok": True}
    assert MonitoringErrorsResponse(as_of="2017-07-18", n_rows=10, mean_wql=0.05, mean_ae=1.0, coverage_80=0.8, wape=0.06, smape=0.07).wape == 0.06
    assert SeriesErrorItem(series_id="1__A", wql=0.05, mae=1.0, coverage_80=0.8).series_id == "1__A"
    inv = InventoryRecommendationsResponse(
        run_id="r1",
        items=[InventoryRecommendationItem(series_id="1__A", reorder_point=10.0, safety_stock=3.0, order_qty=5.0)],
    )
    assert len(inv.items) == 1
    assert InventorySummaryResponse(n_series=1, total_recommended_order=5.0, avg_safety_stock=3.0).n_series == 1
    assert AdaptationEventItem(decision_id="d1", as_of="2017-07-18", strategy="adapter_refit", promoted=True, reason="ok", tier=2, action="adapter_refit").tier == 2
    assert ExplainResponse(series_id="1__A", date="2017-07-19", model_version="ens-1", base_value=1.0, prediction=2.0, contributions=[], by_source=[]).saliency == []
