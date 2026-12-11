"""Tests for drift_detector (A2.5)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.contracts.adaptation import validate_drift_report

try:
    from src.adaptation.drift_detector import detect_drift
except ImportError:
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "drift_detector",
        Path(__file__).resolve().parents[2] / "src" / "adaptation" / "drift_detector.py",
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    detect_drift = _mod.detect_drift


def _make_replay_fixture(
    shift_errors: bool = False,
    shift_covariate: bool = False,
    n_series: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = date(2015, 7, 1)
    end = date(2016, 5, 1)
    shift_date = date(2016, 4, 16)
    n_days = (end - start).days + 1
    rng = np.random.default_rng(42)

    err_rows = []
    pan_rows = []
    for d_idx in range(n_days):
        cur = start + timedelta(days=d_idx)
        is_post_shift = cur >= shift_date

        oil = 50.0 + float(rng.normal(0, 1.0))
        if shift_covariate and is_post_shift:
            oil += 30.0  # large covariate shift -> PSI >> 0.25

        for s_idx in range(n_series):
            sid = f"{s_idx + 1}__GROCERY I"
            y = 100.0 + float(rng.normal(0, 1.0))
            q50 = 100.0
            wql = 0.05 + float(rng.uniform(0, 0.02))
            if shift_errors and is_post_shift:
                y = 200.0  # large bias + WQL jump
                wql = 0.85

            err_rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "model_version": "ens-v1",
                    "q50": q50,
                    "y": y,
                    "wql": wql,
                }
            )
            pan_rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "oil_price": oil,
                    "transactions": 1000.0 + float(rng.normal(0, 5.0)),
                    "temp_max_c": 22.0,
                    "precip_mm": 0.0,
                    "search_index": 50.0,
                    "onpromotion": 0,
                }
            )
    return pd.DataFrame(err_rows), pd.DataFrame(pan_rows)


def test_drift_fires_within_7_days_on_shift() -> None:
    errors, panel = _make_replay_fixture(shift_errors=True, shift_covariate=False)
    report = detect_drift(errors, panel, as_of=date(2016, 4, 23))
    validate_drift_report(report)
    assert report.trigger is True
    assert report.share_series_drifting > 0.10
    assert len(report.series_drift) > 0


def test_drift_no_shift_control() -> None:
    errors, panel = _make_replay_fixture(shift_errors=False, shift_covariate=False)
    report = detect_drift(errors, panel, as_of=date(2016, 4, 23))
    validate_drift_report(report)
    assert report.trigger is False
    assert report.trigger_reason == "none"


def test_drift_covariate_psi_alone_triggers() -> None:
    errors, panel = _make_replay_fixture(shift_errors=False, shift_covariate=True)
    report = detect_drift(errors, panel, as_of=date(2016, 4, 23))
    validate_drift_report(report)
    assert report.trigger is True
    assert "covariate_psi" in report.trigger_reason
    oil_events = [c for c in report.covariate_drift if c.column == "oil_price"]
    assert len(oil_events) == 1 and oil_events[0].psi > 0.25


def test_drift_detector_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                "spec = importlib.util.spec_from_file_location('drift_detector', 'src/adaptation/drift_detector.py'); "
                "mod = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(mod); "
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
