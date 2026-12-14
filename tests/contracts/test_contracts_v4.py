"""Tests for v4 additive contracts (J7.2)."""
from __future__ import annotations

import pytest

from src.contracts.api import (
    AvailabilityEnvelope,
    MetricEntry,
    MetricPayload,
    MonitoringErrorsResponse,
)
from src.contracts.pipeline import pipeline_manifest_uri, validate_pipeline_manifest


def test_v4_metric_entry_and_payload() -> None:
    payload = MetricPayload(
        scope="latest_run",
        dataset="walmart",
        run_id="20120727T0000-lgbm",
        n_series=3331,
        n_rows=12345,
        metrics={
            "mae": MetricEntry(value=123.4, unit="units", status="ok"),
            "wmae": MetricEntry(value=110.2, unit="units", status="ok"),
            "mase": MetricEntry(
                value=None, unit="ratio", status="unavailable", reason="missing_columns:scale"
            ),
        },
    )
    assert payload.metrics["mae"].status == "ok"
    assert payload.metrics["mase"].reason == "missing_columns:scale"


def test_v4_availability_envelope() -> None:
    env = AvailabilityEnvelope(
        status="unavailable",
        reason="empty_for_dataset",
        dataset="walmart",
        items=[],
    )
    assert env.status == "unavailable"
    assert env.items == []


def test_v3_monitoring_errors_backwards_compatible() -> None:
    resp = MonitoringErrorsResponse(
        as_of="2017-07-18",
        n_rows=168,
        mean_wql=0.04652,
        mean_ae=66.56,
        coverage_80=0.81,
    )
    assert resp.wape is None
    assert resp.smape is None


def test_pipeline_manifest_uri_helper() -> None:
    assert pipeline_manifest_uri("favorita") == "f12://monitoring/pipeline/last_run.json"
    assert pipeline_manifest_uri("walmart") == "f12://monitoring/pipeline/walmart/last_run.json"
    validate_pipeline_manifest(
        {
            "schema_version": 1,
            "run_id": "r1",
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T00:01:00Z",
            "ok": True,
            "stages": [],
        }
    )
