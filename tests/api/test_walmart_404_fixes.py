"""Unit tests for Walmart 404 fixes (series errors & signals)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_walmart_series_error_never_404s(monkeypatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)
    resp = client.get("/api/v1/monitoring/errors/series/10__1?dataset=walmart")
    assert resp.status_code == 200
    body = resp.json()
    assert body["dataset"] == "walmart"
    assert body["series_id"] == "10__1"


def test_walmart_series_signals_never_404s(monkeypatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)
    resp = client.get("/api/v1/signals/10__1?days=90&dataset=walmart")
    assert resp.status_code == 200
    body = resp.json()
    assert body["series_id"] == "10__1"
    assert body["status"] in ("ok", "unavailable")
