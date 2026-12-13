"""Tests for B6.8 /api/v1/signals/compare and dataset-aware /signals/ablation."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


def test_signals_compare_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    r_wal = client.get("/api/v1/signals/ablation?dataset=walmart")
    assert r_wal.status_code == 200
    assert r_wal.json()["available"] is True
    assert any(r["dropped_source"] == "markdown" for r in r_wal.json()["rows"])

    r_cmp = client.get("/api/v1/signals/compare")
    assert r_cmp.status_code == 200
    ds = r_cmp.json()["datasets"]
    assert "favorita" in ds and "walmart" in ds
    assert len(ds["favorita"]["shap_source_shares"]) > 0
    assert len(ds["walmart"]["shap_source_shares"]) > 0
    assert "torch" not in sys.modules
