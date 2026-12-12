"""Contract tests for Track A (C2, C3, C4, C6, C7)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.contracts.adaptation import (
    AdaptationDecision,
    ContractError as AdaptationContractError,
    DriftReport,
    validate_adaptation_decision,
    validate_drift_report,
)
from src.contracts.explain import (
    ContractError as ExplainContractError,
    GlobalExplanation,
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import (
    ContractError as ForecastContractError,
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.contracts.registry import (
    ContractError as RegistryContractError,
    ModelRecord,
    Registry,
    validate_registry,
)


def _valid_forecast_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": ["44__GROCERY I", "44__GROCERY I"],
            "cutoff": [date(2017, 7, 18), date(2017, 7, 18)],
            "date": [date(2017, 7, 19), date(2017, 7, 20)],
            "horizon_step": [1, 2],
            "model_name": ["ensemble", "ensemble"],
            "model_version": ["ens-2026.12.20-01", "ens-2026.12.20-01"],
            "q10": [80.0, 85.0],
            "q50": [100.0, 105.0],
            "q90": [120.0, 130.0],
            "mean": [101.0, None],
        }
    )


def test_c3_forecast_frame_valid_and_invalid() -> None:
    df = _valid_forecast_df()
    validate_forecast_frame(df)

    # Quantile crossing: q10 > q50
    crossed = df.copy()
    crossed.loc[0, "q10"] = 110.0
    with pytest.raises(ForecastContractError, match="Quantile crossing"):
        validate_forecast_frame(crossed)

    # Negative value
    negative = df.copy()
    negative.loc[0, "q10"] = -1.0
    with pytest.raises(ForecastContractError, match=">= 0"):
        validate_forecast_frame(negative)

    # Missing column
    with pytest.raises(ForecastContractError, match="missing required columns"):
        validate_forecast_frame(df.drop(columns=["q50"]))


def test_c3_latest_pointer_valid_and_invalid() -> None:
    payload = {
        "schema_version": 1,
        "run_id": "20261220T0300-ens",
        "model_version": "ens-2026.12.20-01",
        "cutoff": "2017-07-18",
        "horizon": 28,
        "created_at": "2026-12-20T03:12:00Z",
        "forecasts_uri": "f12://predictions/20261220T0300-ens/forecasts.parquet",
        "explanations_uri": None,
    }
    ptr = LatestPointer.from_dict(payload)
    validate_latest_pointer(ptr)
    assert ptr.to_dict() == payload

    bad_payload = dict(payload, horizon=99)
    with pytest.raises(ForecastContractError, match="horizon"):
        LatestPointer.from_dict(bad_payload)


def test_c4_registry_valid_and_invalid() -> None:
    payload = {
        "schema_version": 1,
        "champion": "ens-2026.12.20-01",
        "models": [
            {
                "version": "ens-2026.12.20-01",
                "model_type": "ensemble",
                "components": ["chronos_ft-2026.12.18-02", "lgbm_quantile-2026.12.19-01"],
                "artifact_uri": "f12://models/ensemble/ens-2026.12.20-01/",
                "panel_version": "v1",
                "train_end": "2017-06-20",
                "parent_version": None,
                "status": "champion",
                "metrics": {"wql": 0.231, "mase": 0.84, "coverage_80": 0.79},
                "created_at": "2026-12-20T02:40:00Z",
                "notes": "promoted",
            }
        ],
    }
    reg = Registry.from_dict(payload)
    validate_registry(reg)
    assert reg.to_dict() == payload

    # Invalid status
    bad_record = ModelRecord.from_dict(payload["models"][0])
    bad_record.status = "unknown"
    with pytest.raises(RegistryContractError, match="Invalid ModelRecord.status"):
        validate_registry(Registry(champion="ens-2026.12.20-01", models=[bad_record]))


def test_c6_drift_report_and_decision_valid_and_invalid() -> None:
    drift_payload = {
        "schema_version": 1,
        "as_of": "2016-04-24",
        "model_version": "ens-2026.12.20-01",
        "series_drift": [
            {
                "series_id": "44__GROCERY I",
                "detector": "adwin_wql",
                "detected_on": "2016-04-19",
                "severity": 0.42,
            }
        ],
        "covariate_drift": [{"column": "transactions", "psi": 0.31}],
        "share_series_drifting": 0.18,
        "trigger": True,
        "trigger_reason": "share_series_drifting>0.10",
    }
    report = DriftReport.from_dict(drift_payload)
    validate_drift_report(report)
    assert report.to_dict() == drift_payload

    with pytest.raises(AdaptationContractError, match="share_series_drifting"):
        DriftReport.from_dict(dict(drift_payload, share_series_drifting=1.5))

    decision_payload = {
        "schema_version": 1,
        "decision_id": "dec-0042",
        "as_of": "2016-04-24",
        "trigger": "drift",
        "strategy": "lgbm_refit",
        "incumbent_version": "ens-1",
        "candidate_version": "ens-2",
        "incumbent_metrics": {"wql": 0.29, "coverage_80": 0.71},
        "candidate_metrics": {"wql": 0.26, "coverage_80": 0.78},
        "gate": {"min_wql_gain": 0.02, "coverage_band": [0.72, 0.88]},
        "promoted": True,
        "reason": "wql -10.3%, coverage in band",
        "dry_run": False,
        "duration_s": 212.4,
    }
    decision = AdaptationDecision.from_dict(decision_payload)
    validate_adaptation_decision(decision)
    assert decision.to_dict() == decision_payload

    with pytest.raises(AdaptationContractError, match="Invalid AdaptationDecision.strategy"):
        AdaptationDecision.from_dict(dict(decision_payload, strategy="bad_strategy"))


def test_c7_local_and_global_explanations_valid_and_invalid() -> None:
    forecasts = _valid_forecast_df()
    # q50 is 100.0 for 2017-07-19 and 105.0 for 2017-07-20
    local_df = pd.DataFrame(
        {
            "series_id": ["44__GROCERY I", "44__GROCERY I", "44__GROCERY I"],
            "cutoff": [date(2017, 7, 18)] * 3,
            "date": [date(2017, 7, 19), date(2017, 7, 19), date(2017, 7, 20)],
            "horizon_step": [1, 1, 2],
            "model_version": ["ens-2026.12.20-01"] * 3,
            "component": ["lgbm", "lgbm", "lgbm"],
            "feature": ["lag_7", "onpromotion", "lag_7"],
            "feature_value": [90.0, 1.0, None],
            "contribution": [15.0, 5.0, 25.0],
            "signal_source": ["lag_history", "promotion", "lag_history"],
            "base_value": [80.0, 80.0, 80.0],
        }
    )
    validate_local_explanations(local_df, forecasts=forecasts)

    # Violate 0.1% additivity invariant
    bad_local = local_df.copy()
    bad_local.loc[0, "contribution"] = 30.0  # 80 + 30 + 5 = 115 != 100
    with pytest.raises(ExplainContractError, match="Additivity invariant violated"):
        validate_local_explanations(bad_local, forecasts=forecasts)

    global_dict = {
        "schema_version": 1,
        "model_version": "ens-2026.12.20-01",
        "method": "tree_shap+fm_decomposition",
        "by_feature": [
            {"feature": "lag_7", "signal_source": "lag_history", "mean_abs_contribution": 41.2}
        ],
        "by_source": [{"signal_source": "promotion", "share": 0.21}],
    }
    validate_global_explanations(global_dict)
    g_obj = GlobalExplanation.from_dict(global_dict)
    assert g_obj.to_dict() == global_dict

    bad_global = dict(
        global_dict,
        by_source=[{"signal_source": "not_a_source", "share": 0.21}],
    )
    with pytest.raises(ExplainContractError, match="Invalid signal_source"):
        validate_global_explanations(bad_global)


def test_v2_d2_drift_and_adaptation_fields() -> None:
    drift_v2 = DriftReport.from_dict(
        {
            "schema_version": 2,
            "as_of": "2016-04-24",
            "model_version": "ens-v2",
            "share_series_drifting": 0.22,
            "trigger": True,
            "trigger_reason": "share_series_drifting>0.10",
            "shock_class": "macro_shock",
            "persistence_windows": 2,
        }
    )
    validate_drift_report(drift_v2)
    assert drift_v2.shock_class == "macro_shock"
    assert drift_v2.persistence_windows == 2
    assert drift_v2.to_dict()["shock_class"] == "macro_shock"

    # v1 backwards compatibility defaults
    drift_v1 = DriftReport.from_dict(
        {
            "schema_version": 1,
            "as_of": "2016-04-24",
            "model_version": "ens-v1",
            "share_series_drifting": 0.0,
            "trigger": False,
            "trigger_reason": "none",
        }
    )
    assert drift_v1.shock_class == "none"
    assert drift_v1.persistence_windows == 0

    dec_v2 = AdaptationDecision.from_dict(
        {
            "schema_version": 2,
            "decision_id": "dec-v2",
            "as_of": "2016-04-24",
            "trigger": "drift",
            "strategy": "lgbm_refit",
            "incumbent_version": "ens-v1",
            "candidate_version": "ens-v2",
            "incumbent_metrics": {"wql": 0.29},
            "candidate_metrics": {"wql": 0.24},
            "gate": {"min_wql_gain": 0.02},
            "promoted": True,
            "reason": "improved",
            "dry_run": False,
            "duration_s": 12.0,
            "tier": "tier_2",
            "action": "promote",
            "rollback_of": None,
            "post_promotion_check": {"passed": True, "wql_delta": -0.05},
        }
    )
    validate_adaptation_decision(dec_v2)
    d2_dict = dec_v2.to_dict()
    assert d2_dict["tier"] == "tier_2"
    assert d2_dict["action"] == "promote"
    assert d2_dict["post_promotion_check"]["passed"] is True


def test_v2_d3_explain_kind_and_global_fields() -> None:
    forecasts = _valid_forecast_df().iloc[:1].copy()  # 1 row: q50 = 100.0
    local_v2 = pd.DataFrame(
        {
            "series_id": ["44__GROCERY I", "44__GROCERY I", "44__GROCERY I"],
            "cutoff": [date(2017, 7, 18)] * 3,
            "date": [date(2017, 7, 19)] * 3,
            "horizon_step": [1, 1, 1],
            "model_version": ["ens-v2"] * 3,
            "component": ["lgbm", "lgbm", "foundation_model"],
            "feature": ["lag_7", "onpromotion", "context_week_-1"],
            "feature_value": [90.0, 1.0, 95.0],
            "contribution": [15.0, 5.0, 999.0],  # saliency row must be ignored by additivity
            "signal_source": ["lag_history", "promotion", "lag_history"],
            "base_value": [80.0, 80.0, 80.0],
            "kind": ["additive", "additive", "saliency"],
        }
    )
    validate_local_explanations(local_v2, forecasts=forecasts)

    g_v2 = GlobalExplanation.from_dict(
        {
            "schema_version": 2,
            "model_version": "ens-v2",
            "method": "tree_shap+fm_decomposition",
            "by_feature": [
                {"feature": "lag_7", "signal_source": "lag_history", "mean_abs_contribution": 15.0}
            ],
            "by_source": [{"signal_source": "lag_history", "share": 1.0}],
            "attribution_space": "unit",
            "saliency_by_context_week": {"context_week_-1": 12.5},
        }
    )
    validate_global_explanations(g_v2)
    assert g_v2.to_dict()["attribution_space"] == "unit"
    assert g_v2.to_dict()["saliency_by_context_week"] == {"context_week_-1": 12.5}


def test_v2_d4_d5_d6_contracts() -> None:
    from src.contracts.panel import BACKTEST_CUTOFFS_EXT
    from src.contracts.pipeline import PipelineManifest, PipelineStage, validate_pipeline_manifest

    # D4
    assert len(BACKTEST_CUTOFFS_EXT) == 12
    assert BACKTEST_CUTOFFS_EXT[-1] == date(2017, 6, 20)

    # D5
    reg = Registry.from_dict(
        {
            "schema_version": 1,
            "champion": "ens-v2",
            "models": [
                {
                    "version": "ens-v2",
                    "model_type": "ensemble",
                    "artifact_uri": "f12://models/ensemble/ens-v2/",
                    "panel_version": "v1",
                    "train_end": "2017-06-20",
                    "status": "champion",
                    "created_at": "2026-12-20T00:00:00Z",
                    "config_hash": "abc123def456",
                    "metrics": {"wql": 0.21, "wape": 0.14, "smape": 0.16, "coverage_80": 0.80},
                }
            ],
        }
    )
    validate_registry(reg)
    assert reg.to_dict()["models"][0]["config_hash"] == "abc123def456"

    # D6
    manifest = PipelineManifest(
        run_id="pipe-01",
        started_at="2026-12-20T00:00:00Z",
        finished_at="2026-12-20T00:01:00Z",
        ok=True,
        stages=[PipelineStage(name="forecast", status="ok", duration_s=1.2, returncode=0)],
    )
    validate_pipeline_manifest(manifest)
    validate_pipeline_manifest(manifest.to_dict())
