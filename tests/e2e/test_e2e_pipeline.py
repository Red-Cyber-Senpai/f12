"""End-to-end integration test for Track B lifecycle (B3.4)."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.common import storage
from src.contracts.errors import validate_errors_frame
from src.evaluation.errors import score_forecasts


def test_e2e_offline_pipeline_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")

    # 1. Panel -> realized error scoring -> C5 validation
    latest = storage.read_json("f12://predictions/LATEST.json")
    forecasts_df = pd.read_parquet(storage.resolve(latest["forecasts_uri"]))
    panel_df = pd.read_parquet(storage.resolve("f12://processed/panel/v1/panel.parquet"))
    errors_df, summary = score_forecasts(forecasts_df, panel_df)
    validate_errors_frame(errors_df)
    assert summary["n_rows"] == len(forecasts_df)

    # 2. FastAPI /api/v1 full lifecycle
    client = TestClient(app)
    endpoints = [
        "/api/v1/health",
        "/api/v1/series",
        "/api/v1/forecast/1__GROCERY I?run_id=latest&history_days=30",
        "/api/v1/explain/global",
        "/api/v1/explain/1__GROCERY I?date=2017-07-19",
        "/api/v1/models",
        "/api/v1/monitoring/drift",
        "/api/v1/monitoring/errors",
        "/api/v1/adaptation/events?limit=10",
        "/api/v1/signals",
        "/api/v1/signals/1__GROCERY I?days=30",
    ]

    latencies_ms: list[float] = []
    for _ in range(2):
        for ep in endpoints:
            t0 = time.perf_counter()
            resp = client.get(ep)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert resp.status_code == 200, f"{ep} returned {resp.status_code}: {resp.text}"

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 200.0, f"p95 latency {p95_ms:.1f} ms exceeded 200 ms SLA"
    assert "torch" not in sys.modules


def test_locustfile_imports_cleanly() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from tests.load import locustfile; "
                "assert hasattr(locustfile, 'F12ApiUser'); "
                "assert len(locustfile.F12ApiUser.tasks) > 0"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
