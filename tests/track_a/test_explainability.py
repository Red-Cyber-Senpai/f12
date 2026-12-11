"""Tests for explainability_engine (A3.1 / C7)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from typing import Sequence

import numpy as np
import pandas as pd

from src.contracts.explain import (
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import HORIZON
from src.explainability.explainability_engine import explain_batch
from src.forecasting.base import BaseForecaster
from src.forecasting.ensemble_router import EnsembleRouter
from src.forecasting.lgbm_quantile_forecaster import LGBMQuantileForecaster
from src.forecasting.residual_adapter import CovariateResidualAdapter


class ConstantBaseForecaster(BaseForecaster):
    name = "constant_base"
    version = "const-1.0"

    def fit(self, panel: pd.DataFrame, train_end: date) -> "ConstantBaseForecaster":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        sids = list(series_ids) if series_ids is not None else list(dict.fromkeys(panel["series_id"]))
        rows = []
        for sid in sids:
            for step in range(1, horizon + 1):
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff,
                        "date": cutoff + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": self.name,
                        "model_version": self.version,
                        "q10": 80.0,
                        "q50": 100.0,
                        "q90": 120.0,
                        "mean": 100.0,
                    }
                )
        return pd.DataFrame(rows)


def _make_panel(n_days: int = 90) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(101)
    rows = []
    for store_nbr, fam in ((1, "GROCERY I"), (1, "BEVERAGES")):
        sid = f"{store_nbr}__{fam}"
        for d_idx in range(n_days):
            cur = start + timedelta(days=d_idx)
            promo = int(d_idx % 5 == 0)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "store_nbr": store_nbr,
                    "family": fam,
                    "store_type": "A",
                    "city": "Quito",
                    "state": "Pichincha",
                    "cluster": 1,
                    "sales": float(100.0 + 20.0 * promo + rng.normal(0, 2.0)),
                    "onpromotion": promo,
                    "is_holiday_national": 0,
                    "is_holiday_regional": 0,
                    "is_holiday_local": 0,
                    "is_workday": 1,
                    "is_payday": int(cur.day == 15),
                    "event_flag": 0,
                    "oil_price": 50.0,
                    "transactions": 1000.0,
                    "temp_max_c": 22.0,
                    "precip_mm": 0.0,
                    "search_index": 50.0,
                    "is_closed": 0,
                }
            )
    return pd.DataFrame(rows)


def _assert_additivity(local_df: pd.DataFrame, forecasts: pd.DataFrame) -> None:
    agg = local_df.groupby(["series_id", "date"], as_index=False).agg(
        base_value=("base_value", "first"),
        contrib_sum=("contribution", "sum"),
    )
    agg["reconstructed"] = agg["base_value"] + agg["contrib_sum"]
    merged = agg.merge(forecasts[["series_id", "date", "q50"]], on=["series_id", "date"])
    rel_err = (merged["reconstructed"] - merged["q50"]).abs() / merged["q50"].abs().clip(lower=1e-6)
    assert (rel_err <= 0.001).all()


def test_explain_batch_lgbm_adapter_and_ensemble() -> None:
    panel = _make_panel(n_days=90)
    train_end = date(2017, 3, 1)
    cutoff = date(2017, 3, 1)

    # 1. LightGBM
    lgbm = LGBMQuantileForecaster(n_estimators=15).fit(panel, train_end=train_end)
    lgbm_fc = lgbm.predict(panel, cutoff=cutoff)
    lgbm_local, lgbm_global = explain_batch(
        lgbm.version, cutoff, model=lgbm, panel=panel, forecasts=lgbm_fc
    )
    validate_local_explanations(lgbm_local, forecasts=lgbm_fc)
    validate_global_explanations(lgbm_global)
    _assert_additivity(lgbm_local, lgbm_fc)
    assert set(lgbm_local["component"].unique()) == {"lgbm"}

    # 2. Foundation model + Residual Adapter
    base = ConstantBaseForecaster()
    base_train = base.predict(panel, cutoff=date(2017, 2, 1))
    adapter = CovariateResidualAdapter(base_forecaster=base, n_estimators=15).fit(
        panel, train_end=train_end, base_forecasts=base_train
    )
    adap_fc = adapter.predict(panel, cutoff=cutoff)
    adap_local, adap_global = explain_batch(
        adapter.version, cutoff, model=adapter, panel=panel, forecasts=adap_fc
    )
    validate_local_explanations(adap_local, forecasts=adap_fc)
    validate_global_explanations(adap_global)
    _assert_additivity(adap_local, adap_fc)
    assert {"foundation_model", "adapter"}.issubset(set(adap_local["component"].unique()))

    # 3. Ensemble
    ens = EnsembleRouter(components={"lgbm_quantile": lgbm, "residual_adapter": adapter})
    ens.weights = {
        "GROCERY I": {"lgbm_quantile": 0.6, "residual_adapter": 0.4},
        "BEVERAGES": {"lgbm_quantile": 0.3, "residual_adapter": 0.7},
    }
    ens_fc = ens.predict(panel, cutoff=cutoff)
    ens_local, ens_global = explain_batch(
        ens.version,
        cutoff,
        model=ens,
        panel=panel,
        forecasts=ens_fc,
        component_explanations={"lgbm_quantile": lgbm_local, "residual_adapter": adap_local},
    )
    validate_local_explanations(ens_local, forecasts=ens_fc)
    validate_global_explanations(ens_global)
    _assert_additivity(ens_local, ens_fc)


def test_explainability_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.explainability, src.explainability.explainability_engine; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
