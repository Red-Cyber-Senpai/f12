"""Tests for v2 /api/v1/explain endpoints with saliency and v1 fallback (B5.3)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.contracts.api import ExplainResponse


def test_explain_v2_offline_returns_additive_and_saliency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    client = TestClient(app)

    r = client.get("/api/v1/explain/1__GROCERY I?date=2017-07-19")
    assert r.status_code == 200
    resp = ExplainResponse.model_validate(r.json())
    assert len(resp.contributions) == 2
    assert len(resp.saliency) == 8

    reconstructed = resp.base_value + sum(c.contribution for c in resp.contributions)
    rel_err = abs(reconstructed - resp.prediction) / max(abs(resp.prediction), 1e-6)
    assert rel_err <= 0.001


def test_explain_v1_backward_compat_and_slash_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("F12_OFFLINE", raising=False)
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "LATEST.json").write_text(
        '{"schema_version": 1, "run_id": "r1", "model_version": "m1", '
        '"cutoff": "2017-07-18", "horizon": 28, "created_at": "2017-07-18T00:00:00Z", '
        '"forecasts_uri": "f12://predictions/r1/forecasts.parquet", '
        '"explanations_uri": "f12://explanations/r1/"}',
        encoding="utf-8",
    )
    exp_dir = tmp_path / "explanations" / "r1"
    exp_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "series_id": ["1__BREAD/BAKERY"],
            "cutoff": [date(2017, 7, 18)],
            "date": [date(2017, 7, 19)],
            "horizon_step": np.array([1], dtype="int16"),
            "model_version": ["m1"],
            "component": ["lgbm"],
            "feature": ["lag_7"],
            "feature_value": np.array([10.0], dtype="float32"),
            "contribution": np.array([2.0], dtype="float32"),
            "signal_source": ["lag_history"],
            "base_value": np.array([8.0], dtype="float32"),
        }
    ).to_parquet(exp_dir / "local.parquet", index=False)

    client = TestClient(app)
    for path in (
        "/api/v1/explain/1__BREAD/BAKERY",
        "/api/v1/explain/1__BREAD%2FBAKERY",
    ):
        r = client.get(path)
        assert r.status_code == 200
        body = r.json()
        assert body["series_id"] == "1__BREAD/BAKERY"
        assert body["saliency"] == []
