"""Offline E2E flow for Inventory tab: health -> summary -> recommendations -> forecast (B5.1)."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


def test_e2e_inventory_flow_no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/inventory/summary").status_code == 200

    rec_resp = client.get("/api/v1/inventory/recommendations?limit=5")
    assert rec_resp.status_code == 200
    items = rec_resp.json()["items"]
    assert len(items) > 0

    top_series = items[0]["series_id"]
    fc_resp = client.get(f"/api/v1/forecast/{top_series}")
    assert fc_resp.status_code == 200
    assert fc_resp.json()["series_id"] == top_series
    assert "torch" not in sys.modules
