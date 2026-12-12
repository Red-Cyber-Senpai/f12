"""Tests for self-evolving adaptation_engine (A2.6)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.adaptation import run_adaptation, select_strategy
from src.contracts.adaptation import (
    ADAPTATION_STRATEGIES,
    DriftReport,
    validate_adaptation_decision,
)
from src.contracts.registry import ModelRecord
from src.registry import get_champion, promote, register


def _seed_champion() -> None:
    register(
        ModelRecord(
            version="ens-v1",
            model_type="ensemble",
            artifact_uri="f12://models/ensemble/ens-v1/",
            panel_version="v1",
            train_end="2016-04-01",
            status="challenger",
            created_at="2016-04-01T00:00:00Z",
            metrics={"wql": 0.30, "coverage_80": 0.80},
        )
    )
    promote("ens-v1", reason="initial")


def _dummy_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": ["1__GROCERY I", "1__GROCERY I"],
            "date": [date(2016, 4, 20), date(2016, 4, 24)],
            "sales": [100.0, 105.0],
        }
    )


def test_adaptation_no_drift_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    _seed_champion()

    report = DriftReport(
        as_of="2016-04-24",
        model_version="ens-v1",
        share_series_drifting=0.0,
        trigger=False,
        trigger_reason="none",
    )
    decision = run_adaptation(report, _dummy_panel(), as_of=date(2016, 4, 24))
    validate_adaptation_decision(decision)
    assert decision.promoted is False
    assert get_champion().version == "ens-v1"


def test_adaptation_drift_winning_challenger_promoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    _seed_champion()

    report = DriftReport(
        as_of="2016-04-24",
        model_version="ens-v1",
        share_series_drifting=0.25,
        trigger=True,
        trigger_reason="share_series_drifting>0.10",
    )
    decision = run_adaptation(
        report,
        _dummy_panel(),
        as_of=date(2016, 4, 24),
        challenger_builder=lambda strat, pan, d: ("dummy_challenger", "ens-v2"),
        eval_fn=lambda m, pan, d: {"wql": 0.22, "coverage_80": 0.80},
    )
    validate_adaptation_decision(decision)
    assert decision.promoted is True
    assert decision.candidate_version == "ens-v2"
    assert get_champion().version == "ens-v2"


def test_adaptation_drift_losing_challenger_blocked_by_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    _seed_champion()

    report = DriftReport(
        as_of="2016-04-24",
        model_version="ens-v1",
        share_series_drifting=0.25,
        trigger=True,
        trigger_reason="share_series_drifting>0.10",
    )
    decision = run_adaptation(
        report,
        _dummy_panel(),
        as_of=date(2016, 4, 24),
        challenger_builder=lambda strat, pan, d: ("bad_challenger", "ens-bad"),
        eval_fn=lambda m, pan, d: {"wql": 0.35, "coverage_80": 0.80},
    )
    validate_adaptation_decision(decision)
    assert decision.promoted is False
    assert get_champion().version == "ens-v1"


def test_select_strategy_escalation() -> None:
    low = DriftReport("2016-04-24", "ens-v1", 0.12, True, "share>0.10")
    mod = DriftReport("2016-04-24", "ens-v1", 0.25, True, "share>0.10")
    sev = DriftReport("2016-04-24", "ens-v1", 0.45, True, "share>0.10")

    s_low = select_strategy(low)
    s_mod = select_strategy(mod)
    s_sev = select_strategy(sev)

    assert s_low in ADAPTATION_STRATEGIES and s_low == "adapter_refit"
    assert s_mod in ADAPTATION_STRATEGIES and s_mod == "lgbm_refit"
    assert s_sev in ADAPTATION_STRATEGIES and s_sev == "chronos_finetune"


def test_adaptation_handles_empty_ensemble_champion_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta
    from src.forecasting.ensemble_router import EnsembleRouter

    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    _seed_champion()

    start = date(2016, 3, 1)
    panel = pd.DataFrame(
        [
            {"series_id": "1__GROCERY I", "date": start + timedelta(days=i), "sales": 100.0}
            for i in range(60)
        ]
    )
    report = DriftReport(
        as_of="2016-04-24",
        model_version="ens-v1",
        share_series_drifting=0.15,
        trigger=True,
        trigger_reason="share_series_drifting>0.10",
    )
    empty_ens = EnsembleRouter(version="ens-v1")
    decision = run_adaptation(
        report,
        panel,
        as_of=date(2016, 4, 24),
        champion_model=empty_ens,
        config={"min_wql_gain": 0.02, "coverage_band": [0.0, 1.0]},
    )
    validate_adaptation_decision(decision)


def test_adaptation_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.adaptation, src.adaptation.adaptation_engine; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
