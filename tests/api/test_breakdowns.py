"""Tests for B6.3 /monitoring/errors/by-tier, by-level, and by-fold endpoints."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.contracts.api import MonitoringErrorsByLevelResponse, MonitoringErrorsByTierResponse


def test_breakdowns_endpoints_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    r_tier = client.get("/api/v1/monitoring/errors/by-tier?dataset=favorita")
    assert r_tier.status_code == 200
    tier_resp = MonitoringErrorsByTierResponse.model_validate(r_tier.json())
    assert {t.tier for t in tier_resp.tiers} == {"low", "medium", "high"}

    r_lvl = client.get("/api/v1/monitoring/errors/by-level?dataset=favorita")
    assert r_lvl.status_code == 200
    lvl_resp = MonitoringErrorsByLevelResponse.model_validate(r_lvl.json())
    assert [lv.level for lv in lvl_resp.levels] == [
        "series",
        "store_total",
        "family_total",
        "chain_total",
    ]

    r_fold = client.get("/api/v1/monitoring/errors/by-fold?dataset=favorita")
    assert r_fold.status_code == 200
    rows = r_fold.json()["rows"]
    dec_rows = [r for r in rows if r["cutoff"] == "2016-12-06"]
    assert len(dec_rows) == 1
    assert dec_rows[0]["is_december_fold"] is True
    assert "torch" not in sys.modules
