"""End-to-end v3 demo flow test across Favorita and Walmart (B6.10)."""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


def test_v3_demo_flow_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    # 1. Health & Datasets
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["pipeline"]["ok"] is True

    r_ds = client.get("/api/v1/datasets")
    assert r_ds.status_code == 200
    ds_ids = {d["dataset_id"] for d in r_ds.json()["datasets"]}
    assert {"favorita", "walmart"}.issubset(ds_ids)

    # 2. Both Favorita and Walmart across core endpoints
    for ds in ("favorita", "walmart"):
        series = client.get(f"/api/v1/series?dataset={ds}").json()
        assert len(series) > 0
        sid = series[0]["series_id"]

        assert client.get(f"/api/v1/forecast/{sid}?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/monitoring/errors?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/monitoring/errors/by-tier?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/monitoring/errors/by-level?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/inventory/summary?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/inventory/recommendations?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/explain/global?dataset={ds}").status_code == 200

        r_exp = client.get(f"/api/v1/explain/{sid}?dataset={ds}")
        assert r_exp.status_code == 200
        exp = r_exp.json()
        reconstructed = exp["base_value"] + sum(c["contribution"] for c in exp["contributions"])
        rel_err = abs(reconstructed - exp["prediction"]) / max(abs(exp["prediction"]), 1e-6)
        assert rel_err <= 0.001

    # 3. December fold flag & adaptation/pipeline
    folds = client.get("/api/v1/monitoring/errors/by-fold?dataset=favorita").json()["rows"]
    dec = [r for r in folds if r["cutoff"] == "2016-12-06"]
    assert len(dec) == 1 and dec[0]["is_december_fold"] is True

    assert client.get("/api/v1/monitoring/drift").status_code == 200
    assert client.get("/api/v1/adaptation/events").status_code == 200
    assert client.get("/api/v1/adaptation/replay-summary").status_code == 200
    assert client.get("/api/v1/pipeline/status").status_code == 200

    # 4. Cross-dataset signals comparison
    cmp_resp = client.get("/api/v1/signals/compare")
    assert cmp_resp.status_code == 200
    assert {"favorita", "walmart"}.issubset(cmp_resp.json()["datasets"].keys())

    assert "torch" not in sys.modules
