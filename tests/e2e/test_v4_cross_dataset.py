"""Phase 4 (B7.14) cross-dataset E2E & regression tests."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app


def test_cross_dataset_routes_and_metric_parity(monkeypatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    for ds in ("favorita", "walmart"):
        assert client.get(f"/api/v1/health?dataset={ds}").status_code == 200
        series_resp = client.get(f"/api/v1/series?dataset={ds}")
        assert series_resp.status_code == 200
        assert client.get(f"/api/v1/explain/global?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/signals/ablation?dataset={ds}").status_code == 200
        assert client.get(f"/api/v1/models?dataset={ds}").status_code == 200

        err_resp = client.get(f"/api/v1/monitoring/errors?dataset={ds}")
        assert err_resp.status_code == 200
        mp = err_resp.json()["metric_payload"]
        if ds == "favorita":
            assert mp["metrics"]["wmae"]["status"] == "not_applicable"
            assert mp["metrics"]["wmae"]["reason"] == "undefined_for_dataset"
        else:
            assert "wmae" in mp["metrics"]


def test_unavailable_state_envelope_for_walmart_models(monkeypatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)
    resp = client.get("/api/v1/models?dataset=walmart")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "unavailable"
    assert body["reason"] == "empty_for_dataset"


def test_no_hardcoded_report_literals_in_api_or_frontend() -> None:
    forbidden = ("0.04652", "66.56", "1077.30")
    roots = [Path("src/api"), Path("dashboard/frontend/src")]
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".js", ".jsx", ".ts", ".tsx"}:
                text = path.read_text(encoding="utf-8")
                for lit in forbidden:
                    assert lit not in text, f"Found hardcoded literal {lit} in {path}"
