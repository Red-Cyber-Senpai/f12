"""Tests for FastAPI /api/v1 endpoints against offline B0.5 fixtures (B2.1, B2.2)."""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.contracts.api import (
    ExplainResponse,
    ForecastResponse,
    GlobalExplainResponse,
    HealthResponse,
    SeriesItem,
)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    return TestClient(app)


def test_health_and_series(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    health = HealthResponse.model_validate(r.json())
    assert health.status == "ok"
    assert health.storage_ok is True
    assert health.champion is not None
    assert health.latest_run_id is not None

    r_series = client.get("/api/v1/series")
    assert r_series.status_code == 200
    items = [SeriesItem.model_validate(x) for x in r_series.json()]
    assert len(items) == 6


def test_forecast_and_404(client: TestClient) -> None:
    r = client.get("/api/v1/forecast/1__GROCERY I?run_id=latest&history_days=30")
    assert r.status_code == 200
    resp = ForecastResponse.model_validate(r.json())
    assert resp.series_id == "1__GROCERY I"
    assert len(resp.history) == 30
    assert len(resp.forecast) == 28

    r_404 = client.get("/api/v1/forecast/999__UNKNOWN")
    assert r_404.status_code == 404


def test_explain_local_and_global(client: TestClient) -> None:
    r_glob = client.get("/api/v1/explain/global")
    assert r_glob.status_code == 200
    glob = GlobalExplainResponse.model_validate(r_glob.json())
    assert len(glob.by_source) >= 1

    r_loc = client.get("/api/v1/explain/1__GROCERY I?date=2017-07-19")
    assert r_loc.status_code == 200
    loc = ExplainResponse.model_validate(r_loc.json())
    assert loc.series_id == "1__GROCERY I"
    assert len(loc.contributions) >= 1

    r_404 = client.get("/api/v1/explain/999__UNKNOWN")
    assert r_404.status_code == 404


def test_models_adaptation_and_monitoring(client: TestClient) -> None:
    r_mod = client.get("/api/v1/models")
    assert r_mod.status_code == 200
    assert "champion" in r_mod.json()

    r_ev = client.get("/api/v1/adaptation/events?limit=10")
    assert r_ev.status_code == 200
    assert len(r_ev.json()) >= 1

    r_drift = client.get("/api/v1/monitoring/drift")
    assert r_drift.status_code == 200
    assert "trigger" in r_drift.json()

    r_err = client.get("/api/v1/monitoring/errors")
    assert r_err.status_code == 200
    assert r_err.json()["n_rows"] > 0


def test_signals_endpoints(client: TestClient) -> None:
    r = client.get("/api/v1/signals")
    assert r.status_code == 200
    body = r.json()
    assert "signals" in body

    r_ser = client.get("/api/v1/signals/1__GROCERY I?days=30")
    assert r_ser.status_code == 200
    ser_body = r_ser.json()
    assert ser_body["series_id"] == "1__GROCERY I"
    assert len(ser_body["points"]) == 30

    r_404 = client.get("/api/v1/signals/999__UNKNOWN")
    assert r_404.status_code == 404


def test_series_id_with_slash_routes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api.services import storage_reader

    monkeypatch.setattr(
        storage_reader,
        "get_forecast",
        lambda series_id, run_id="latest", history_days=90, dataset="favorita": ForecastResponse(
            series_id=series_id,
            model_version="ens-1",
            cutoff="2017-07-18",
            history=[],
            forecast=[],
        ),
    )
    monkeypatch.setattr(
        storage_reader,
        "get_local_explain",
        lambda series_id, target_date=None, dataset="favorita": ExplainResponse(
            series_id=series_id,
            date="2017-07-19",
            model_version="ens-1",
            base_value=10.0,
            prediction=12.0,
            contributions=[],
            by_source=[],
        ),
    )
    monkeypatch.setattr(
        storage_reader,
        "get_series_signals",
        lambda series_id, days=90: {"series_id": series_id, "points": []},
    )

    for path in (
        "/api/v1/forecast/1__BREAD/BAKERY",
        "/api/v1/explain/1__BREAD/BAKERY",
        "/api/v1/signals/1__BREAD/BAKERY",
    ):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.json()["series_id"] == "1__BREAD/BAKERY"


def test_monitoring_errors_normalized_wql(client: TestClient) -> None:
    r = client.get("/api/v1/monitoring/errors")
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["mean_wql"] < 1.0


def test_api_import_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import src.api.main; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
