"""Tests for D7 monitoring v2, per-series drilldown, and /health pipeline (B4.6)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.common import storage
from src.evaluation.metrics import compute_metrics


def test_monitoring_errors_v2_and_health_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["pipeline"] is not None
    assert h["pipeline"]["ok"] is True

    r_err = client.get("/api/v1/monitoring/errors")
    assert r_err.status_code == 200
    err = r_err.json()
    raw_df = pd.read_parquet(storage.resolve("f12://monitoring/errors/2017-07-18.parquet"))
    expected = compute_metrics(raw_df)
    assert err["mean_wql"] == pytest.approx(expected["wql"], abs=1e-6)
    assert err["wape"] == pytest.approx(expected["wape"], abs=1e-6)
    assert err["smape"] == pytest.approx(expected["smape"], abs=1e-6)


def test_series_error_drilldown_with_slash_and_missing_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("F12_OFFLINE", raising=False)
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    err_dir = tmp_path / "monitoring" / "errors"
    err_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "series_id": ["1__BREAD/BAKERY"],
            "cutoff": [date(2017, 7, 18)],
            "date": [date(2017, 7, 19)],
            "horizon_step": np.array([1], dtype="int16"),
            "model_name": ["ensemble"],
            "model_version": ["ens-1"],
            "q10": np.array([40.0], dtype="float32"),
            "q50": np.array([50.0], dtype="float32"),
            "q90": np.array([60.0], dtype="float32"),
            "mean": np.array([50.0], dtype="float32"),
            "y": np.array([52.0], dtype="float32"),
            "wql": np.array([0.02], dtype="float32"),
            "ae": np.array([2.0], dtype="float32"),
            "covered_80": np.array([True], dtype="bool"),
        }
    )
    df.to_parquet(err_dir / "2017-07-18.parquet", index=False)

    client = TestClient(app)
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["pipeline"] is None

    for path in (
        "/api/v1/monitoring/errors/series/1__BREAD/BAKERY",
        "/api/v1/monitoring/errors/series/1__BREAD%2FBAKERY",
    ):
        r = client.get(path)
        assert r.status_code == 200
        body = r.json()
        assert body["series_id"] == "1__BREAD/BAKERY"
        assert body["volume_class"] == "medium"

    assert client.get("/api/v1/monitoring/errors/series/999__NONE").status_code == 404

    r_worst = client.get("/api/v1/monitoring/errors/worst?limit=5")
    assert r_worst.status_code == 200
    assert len(r_worst.json()) == 1
    assert r_worst.json()[0]["series_id"] == "1__BREAD/BAKERY"
