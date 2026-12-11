"""Tests for EnsembleRouter (A2.3)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.contracts.forecasting import Forecaster, HORIZON, validate_forecast_frame
from src.forecasting import build_forecaster, load_forecaster
from src.forecasting.base import BaseForecaster
from src.forecasting.ensemble_router import EnsembleRouter, WEIGHTS_FILENAME, _compute_wql


class FamilyBiasDummy(BaseForecaster):
    """Dummy C2 Forecaster returning fixed per-family predictions."""

    def __init__(self, name: str, version: str, family_preds: dict[str, float]) -> None:
        self.name = name
        self.version = version
        self.family_preds = family_preds

    def fit(self, panel: pd.DataFrame, train_end: date) -> "FamilyBiasDummy":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        sids = list(series_ids) if series_ids is not None else ["1__GROCERY I", "1__BEVERAGES"]
        rows = []
        for sid in sids:
            fam = sid.split("__", 1)[1]
            val = self.family_preds[fam]
            for step in range(1, horizon + 1):
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": self.name,
                        "model_version": self.version,
                        "q10": max(0.0, val - 5.0),
                        "q50": val,
                        "q90": val + 5.0,
                        "mean": val,
                    }
                )
        return pd.DataFrame(rows)


def _make_two_family_panel(n_days: int = 90) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rows = []
    for d_idx in range(n_days):
        cur = start + timedelta(days=d_idx)
        rows.append(
            {
                "series_id": "1__GROCERY I",
                "date": cur,
                "family": "GROCERY I",
                "sales": 100.0,
            }
        )
        rows.append(
            {
                "series_id": "1__BEVERAGES",
                "date": cur,
                "family": "BEVERAGES",
                "sales": 200.0,
            }
        )
    return pd.DataFrame(rows)


def test_ensemble_per_family_weights_and_beats_best_single() -> None:
    panel = _make_two_family_panel(n_days=90)
    comp_a = FamilyBiasDummy("comp_a", "a-1.0", {"GROCERY I": 100.0, "BEVERAGES": 50.0})
    comp_b = FamilyBiasDummy("comp_b", "b-1.0", {"GROCERY I": 20.0, "BEVERAGES": 200.0})

    router = EnsembleRouter(components={"comp_a": comp_a, "comp_b": comp_b}, temperature=0.05)
    assert isinstance(router, Forecaster)

    train_end = date(2017, 3, 1)
    router.fit(panel, train_end=train_end)

    assert router.weights["GROCERY I"]["comp_a"] > router.weights["GROCERY I"]["comp_b"]
    assert router.weights["BEVERAGES"]["comp_b"] > router.weights["BEVERAGES"]["comp_a"]

    eval_cutoff = date(2017, 3, 1)
    ens_preds = router.predict(panel, cutoff=eval_cutoff, horizon=28)
    validate_forecast_frame(ens_preds)

    actuals = panel.copy()
    wql_a = _compute_wql(comp_a.predict(panel, eval_cutoff).merge(actuals, on=["series_id", "date"]))
    wql_b = _compute_wql(comp_b.predict(panel, eval_cutoff).merge(actuals, on=["series_id", "date"]))
    wql_ens = _compute_wql(ens_preds.merge(actuals, on=["series_id", "date"]))
    assert wql_ens < min(wql_a, wql_b)


def test_ensemble_factory_and_save_load_roundtrip(tmp_path: Path) -> None:
    empty_ens = build_forecaster("ensemble")
    assert isinstance(empty_ens, EnsembleRouter)
    assert empty_ens.name == "ensemble"

    panel = _make_two_family_panel(n_days=90)
    comp_a = FamilyBiasDummy("comp_a", "a-1.0", {"GROCERY I": 100.0, "BEVERAGES": 50.0})
    comp_b = FamilyBiasDummy("comp_b", "b-1.0", {"GROCERY I": 20.0, "BEVERAGES": 200.0})

    router = EnsembleRouter(components=[comp_a, comp_b], temperature=0.05)
    router.fit(panel, train_end=date(2017, 3, 1))
    preds_before = router.predict(panel, cutoff=date(2017, 3, 1))

    save_dir = tmp_path / "ensemble_model"
    router.save(str(save_dir))
    assert (save_dir / WEIGHTS_FILENAME).exists()

    loaded = load_forecaster(str(save_dir))
    assert isinstance(loaded, EnsembleRouter)
    assert loaded.weights == router.weights
    assert loaded.component_versions == {"comp_a": "a-1.0", "comp_b": "b-1.0"}

    preds_after = loaded.predict(panel, cutoff=date(2017, 3, 1))
    pd.testing.assert_frame_equal(preds_before, preds_after)
