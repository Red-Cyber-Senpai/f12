"""Tests for B6.7 multi-dataset /api/v1/* endpoints."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.contracts.api import DatasetsResponse
from src.contracts.dataset import get_spec


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    return TestClient(app)


def test_datasets_endpoint_and_unknown_dataset_404(client: TestClient) -> None:
    r = client.get("/api/v1/datasets")
    assert r.status_code == 200
    ds = DatasetsResponse.model_validate(r.json())
    ids = [d.dataset_id for d in ds.datasets]
    assert "favorita" in ids
    assert "walmart" in ids

    wal = next(d for d in ds.datasets if d.dataset_id == "walmart")
    assert wal.horizon == get_spec("walmart").horizon
    assert wal.freq == get_spec("walmart").freq

    assert client.get("/api/v1/series?dataset=does_not_exist").status_code == 404
    assert client.get("/api/v1/health?dataset=does_not_exist").status_code == 404


def test_walmart_and_favorita_offline_parity(client: TestClient) -> None:
    # Omitting ?dataset= must match ?dataset=favorita byte-for-byte
    assert client.get("/api/v1/series").json() == client.get("/api/v1/series?dataset=favorita").json()

    # Walmart endpoints
    r_ser = client.get("/api/v1/series?dataset=walmart")
    assert r_ser.status_code == 200
    sid = r_ser.json()[0]["series_id"]

    assert client.get(f"/api/v1/forecast/{sid}?dataset=walmart").status_code == 200
    assert client.get("/api/v1/monitoring/errors?dataset=walmart").status_code == 200
    assert client.get("/api/v1/monitoring/errors/by-tier?dataset=walmart").status_code == 200
    assert client.get("/api/v1/monitoring/errors/by-level?dataset=walmart").status_code == 200
    assert client.get("/api/v1/explain/global?dataset=walmart").status_code == 200
    assert client.get(f"/api/v1/explain/{sid}?dataset=walmart").status_code == 200
    assert client.get("/api/v1/inventory/summary?dataset=walmart").status_code == 200
    assert client.get("/api/v1/inventory/recommendations?dataset=walmart").status_code == 200
    assert "torch" not in sys.modules
