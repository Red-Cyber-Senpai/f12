"""Tests for B5.4 endpoints: adaptation v2, replay-summary, pipeline/status, signals/ablation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


def test_b54_offline_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    r_ev = client.get("/api/v1/adaptation/events")
    assert r_ev.status_code == 200
    ev = r_ev.json()[0]
    assert ev["tier"] == 2
    assert ev["action"] == "adapter_refit"
    assert ev.get("rollback_of") is None

    r_rep = client.get("/api/v1/adaptation/replay-summary")
    assert r_rep.status_code == 200
    assert r_rep.json()["available"] is True
    assert r_rep.json()["source"] == "offline_fixture"

    r_pipe = client.get("/api/v1/pipeline/status")
    assert r_pipe.status_code == 200
    assert r_pipe.json()["available"] is True
    assert len(r_pipe.json()["stages"]) == 2

    r_abl = client.get("/api/v1/signals/ablation")
    assert r_abl.status_code == 200
    assert r_abl.json()["available"] is True
    assert len(r_abl.json()["rows"]) >= 2


def test_b54_live_csvs_and_missing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("F12_OFFLINE", raising=False)
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    (tmp_path / "experiments" / "reports").mkdir(parents=True)
    (tmp_path / "experiments" / "reports" / "p5_replay_summary.csv").write_text(
        "policy,overall_wql,post_eq_wql,coverage_80\nstatic,0.1,0.2,0.7\n",
        encoding="utf-8",
    )
    (tmp_path / "reports").mkdir(parents=True)
    (tmp_path / "reports" / "signal_ablation_v2.csv").write_text(
        "dropped_source,delta_wql,delta_wql_ci_low,delta_wql_ci_high,delta_mae,significant\n"
        "weather,0.01,0.005,0.015,0.5,True\n",
        encoding="utf-8",
    )

    client = TestClient(app)
    assert client.get("/api/v1/pipeline/status").json()["available"] is False
    assert client.get("/api/v1/adaptation/replay-summary").json()["rows"][0]["policy"] == "static"
    assert client.get("/api/v1/signals/ablation").json()["rows"][0]["dropped_source"] == "weather"
