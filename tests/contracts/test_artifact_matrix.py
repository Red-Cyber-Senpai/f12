"""Artifact matrix readiness tests (B7.7)."""
from __future__ import annotations

import os
from pathlib import Path

from scripts.track_b.audit_artifacts import audit_dataset
from src.common import storage


def test_audit_artifacts_offline_returns_explicit_statuses(monkeypatch) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    rows = []
    for ds in ("favorita", "walmart"):
        rows.extend(audit_dataset(storage, ds))

    assert len(rows) == 18
    for row in rows:
        assert row["status"] in ("ok", "unavailable", "not_applicable")
        if row["status"] != "ok":
            assert row["reason"], f"Missing reason for {row}"
