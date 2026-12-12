"""Tests for C4 Model Registry library and legacy converter (A0.5)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.track_a.convert_legacy_registry import convert_legacy_dict
from src.contracts.registry import ContractError, ModelRecord, validate_registry
from src.registry import (
    get_champion,
    get_model,
    load_registry,
    promote,
    register,
    rollback,
)


def _make_record(version: str, status: str = "challenger") -> ModelRecord:
    return ModelRecord(
        version=version,
        model_type="ensemble",
        artifact_uri=f"f12://models/ensemble/{version}/",
        panel_version="v1",
        train_end="2017-06-20",
        status=status,
        created_at="2026-12-20T02:40:00Z",
        metrics={"wql": 0.23, "coverage_80": 0.80},
    )


def test_registry_register_promote_rollback_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))

    # Register v1 and promote
    register(_make_record("ens-v1", status="challenger"))
    promote("ens-v1", reason="initial champion")
    assert get_champion().version == "ens-v1"
    assert get_model("ens-v1").status == "champion"

    # Duplicate version rejected
    with pytest.raises(ContractError, match="already registered"):
        register(_make_record("ens-v1", status="challenger"))

    # Register v2 challenger and promote -> v1 retired
    register(_make_record("ens-v2", status="challenger"))
    promote("ens-v2", reason="better wql")
    assert get_champion().version == "ens-v2"
    assert get_model("ens-v1").status == "retired"

    # Rollback to v1 -> v2 retired, v1 champion
    rollback("ens-v1", reason="regression in prod")
    assert get_champion().version == "ens-v1"
    assert get_model("ens-v2").status == "retired"

    reg = load_registry()
    validate_registry(reg)
    assert reg.champion == "ens-v1"


def test_convert_legacy_registry() -> None:
    legacy = {
        "models": [
            {"model_id": "lgbm_v0", "type": "lgbm", "path": "models/lgbm_v0"},
            {"version": "chronos_v0", "model_type": "chronos"},
        ]
    }
    reg = convert_legacy_dict(legacy)
    validate_registry(reg)
    assert reg.champion is None
    assert len(reg.models) == 2
    assert all(m.status == "retired" for m in reg.models)


def test_convert_legacy_registry_dict_keyed_schema() -> None:
    legacy = {
        "active_model": "lgbm_quantile_adapted_20261209_205525",
        "previous_model": "v2_candidate_lightgbm",
        "models": {
            "v1_incumbent_lightgbm": {
                "path": "models/registry/v1_incumbent_lightgbm.pkl",
                "status": "rollback_available",
            },
            "lgbm_quantile_adapted_20261209_205525": {
                "path": "models/registry/lgbm_quantile_adapted_20261209_205525.pkl",
                "family": "lightgbm_quantile",
                "status": "active",
                "wape": 16.4322,
                "mae": 99.8928,
                "pinball_loss": 32.0723,
                "coverage_80": 0.7878,
            },
        },
    }
    reg = convert_legacy_dict(legacy)
    validate_registry(reg)
    assert reg.champion is None
    assert len(reg.models) == 2
    assert all(m.status == "retired" for m in reg.models)

    by_ver = {m.version: m for m in reg.models}
    v1 = by_ver["v1_incumbent_lightgbm"]
    assert v1.artifact_uri == "f12://models/legacy/registry/v1_incumbent_lightgbm.pkl"

    adapted = by_ver["lgbm_quantile_adapted_20261209_205525"]
    assert adapted.model_type == "lightgbm_quantile"
    assert adapted.artifact_uri == "f12://models/legacy/registry/lgbm_quantile_adapted_20261209_205525.pkl"
    assert adapted.metrics["wape"] == pytest.approx(16.4322)
    assert adapted.metrics["coverage_80"] == pytest.approx(0.7878)


def test_registry_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.registry, src.registry.registry; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
