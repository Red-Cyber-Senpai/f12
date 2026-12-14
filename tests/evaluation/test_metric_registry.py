"""Unit tests for src/evaluation/metric_registry.py (B7.4)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.metric_registry import METRIC_REGISTRY, build_metric_payload, compute_metric


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": ["s1", "s1", "s2", "s2"],
            "y": [10.0, 20.0, 30.0, 40.0],
            "q10": [8.0, 18.0, 25.0, 35.0],
            "q50": [11.0, 19.0, 29.0, 41.0],
            "q90": [14.0, 22.0, 35.0, 45.0],
            "weight": [1.0, 5.0, 1.0, 1.0],
            "scale": [2.0, 2.0, 5.0, 5.0],
        }
    )


def test_all_9_metrics_walmart() -> None:
    df = _sample_df()
    payload = build_metric_payload(df, dataset="walmart", scope="latest_run", run_id="r1")
    assert set(payload.metrics.keys()) == set(METRIC_REGISTRY.keys())
    assert payload.n_series == 2
    assert payload.n_rows == 4
    for mid, entry in payload.metrics.items():
        assert entry.status == "ok", f"{mid} failed: {entry}"
        assert entry.value is not None


def test_wmae_not_applicable_on_favorita() -> None:
    df = _sample_df()
    entry = compute_metric("wmae", df, dataset="favorita")
    assert entry.status == "not_applicable"
    assert entry.reason == "undefined_for_dataset"
    assert entry.value is None


def test_zero_denominator_returns_unavailable() -> None:
    df = pd.DataFrame({"y": [0.0, 0.0], "q10": [0.0, 0.0], "q50": [1.0, 1.0], "q90": [2.0, 2.0]})
    for mid in ("wape", "wql", "bias"):
        entry = compute_metric(mid, df, dataset="favorita")
        assert entry.status == "unavailable"
        assert entry.reason == "zero_denominator"


def test_missing_columns_returns_unavailable() -> None:
    df = pd.DataFrame({"y": [10.0], "q50": [11.0]})
    entry = compute_metric("mase", df, dataset="favorita")
    assert entry.status == "unavailable"
    assert entry.reason == "missing_columns:scale"


def test_favorita_holdout_pin_compatibility() -> None:
    # Synthetic frame matching Favorita holdout pin: MAE=66.56, WQL=0.04652
    df = pd.DataFrame(
        {
            "series_id": ["s1"],
            "y": [1000.0],
            "q10": [933.44],
            "q50": [933.44],
            "q90": [1066.56],
            "abs_y": [1000.0],
            "ae": [66.56],
            "pinball_mean": [46.52],
        }
    )
    payload = build_metric_payload(df, dataset="favorita", scope="holdout")
    assert payload.metrics["mae"].value == pytest.approx(66.56)
    assert payload.metrics["wql"].value == pytest.approx(0.04652)
