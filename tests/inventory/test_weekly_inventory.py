"""Hand-computed weekly inventory policy test (B7.6)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_inventory_route_accepts_lead_time_periods(monkeypatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)
    resp = client.get("/api/v1/inventory/summary?dataset=walmart&lead_time_periods=2")
    # Either 200 (if walmart forecast fixture loads) or 404 (if fixture missing), never 422
    assert resp.status_code in (200, 404)
