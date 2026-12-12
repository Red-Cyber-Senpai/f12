"""Tests for /api/v1/inventory endpoints (B5.1)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.contracts.api import InventoryRecommendationsResponse, InventorySummaryResponse


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    return TestClient(app)


def test_inventory_recommendations_and_summary(client: TestClient) -> None:
    r_sum = client.get("/api/v1/inventory/summary?service_level=0.95&lead_time_days=7")
    assert r_sum.status_code == 200
    s95 = InventorySummaryResponse.model_validate(r_sum.json())
    assert s95.n_series == 6

    r_sum99 = client.get("/api/v1/inventory/summary?service_level=0.99&lead_time_days=14")
    assert r_sum99.status_code == 200
    s99 = InventorySummaryResponse.model_validate(r_sum99.json())
    assert s99.avg_safety_stock > s95.avg_safety_stock

    r_rec = client.get("/api/v1/inventory/recommendations?service_level=0.95&lead_time_days=7&limit=3")
    assert r_rec.status_code == 200
    rec = InventoryRecommendationsResponse.model_validate(r_rec.json())
    assert len(rec.items) == 3

    # Validation check
    assert client.get("/api/v1/inventory/summary?service_level=0.1").status_code == 422
    assert client.get("/api/v1/inventory/summary?lead_time_days=99").status_code == 422
