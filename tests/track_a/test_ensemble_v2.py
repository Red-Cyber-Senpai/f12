"""Tests for Sparse EnsembleRouter v2 (A4.3)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.contracts.forecasting import validate_forecast_frame
from src.forecasting.ensemble_router import EnsembleRouter, _prune_and_renormalize


def _make_panel_and_components(n_days: int = 90) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    start = date(2017, 1, 1)
    rows = []
    for d_idx in range(n_days):
        cur = start + timedelta(days=d_idx)
        rows.append({"series_id": "1__GROCERY I", "date": cur, "family": "GROCERY I", "sales": 100.0})
        rows.append({"series_id": "1__BEVERAGES", "date": cur, "family": "BEVERAGES", "sales": 200.0})
    panel = pd.DataFrame(rows)

    cutoff = date(2017, 2, 1)
    comp_specs = {
        "good_a": {"GROCERY I": 100.0, "BEVERAGES": 150.0},
        "good_b": {"GROCERY I": 50.0, "BEVERAGES": 200.0},
        "noisy_bad": {"GROCERY I": 10.0, "BEVERAGES": 10.0},
    }
    comp_dfs: dict[str, pd.DataFrame] = {}
    for cname, f_map in comp_specs.items():
        c_rows = []
        for sid, fam in (("1__GROCERY I", "GROCERY I"), ("1__BEVERAGES", "BEVERAGES")):
            v = f_map[fam]
            for step in range(1, 29):
                c_rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": cname,
                        "model_version": f"{cname}-1.0",
                        "q10": max(0.0, v - 5.0),
                        "q50": v,
                        "q90": v + 5.0,
                        "mean": v,
                    }
                )
        comp_dfs[cname] = pd.DataFrame(c_rows)
    return panel, comp_dfs


def test_sparse_weight_pruning_and_renormalization() -> None:
    w = np.array([0.02, 0.03, 0.55, 0.40])
    pruned = _prune_and_renormalize(w, min_weight=0.05)
    assert pruned[0] == 0.0 and pruned[1] == 0.0
    np.testing.assert_allclose(np.sum(pruned), 1.0)


def test_ensemble_v2_prunes_bad_candidate_and_predicts_valid() -> None:
    panel, comp_dfs = _make_panel_and_components()
    router = EnsembleRouter(version="ensemble-v2")
    info = router.fit_sparse_weights(comp_dfs, panel, alpha_shrink=0.5, min_weight=0.05, min_rows=10)

    assert info["global_weights"]["noisy_bad"] == 0.0
    preds = router.predict(panel, cutoff=date(2017, 2, 1), component_forecasts=comp_dfs)
    validate_forecast_frame(preds)


def test_ensemble_v2_best_single_fallback() -> None:
    panel, comp_dfs = _make_panel_and_components()
    # Make good_a exact on both families so no ensemble can beat it
    exact_df = comp_dfs["good_a"].copy()
    exact_df.loc[exact_df["series_id"] == "1__BEVERAGES", ["q10", "q50", "q90", "mean"]] = [
        195.0, 200.0, 205.0, 200.0
    ]
    comp_dfs["good_a"] = exact_df

    router = EnsembleRouter(version="ensemble-v2")
    info = router.fit_sparse_weights(comp_dfs, panel)
    assert info["fallback_to_single"] is True
    assert info["used_model"] == "good_a"
    assert info["global_weights"]["good_a"] == 1.0


def test_ensemble_v2_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.forecasting.ensemble_router; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
