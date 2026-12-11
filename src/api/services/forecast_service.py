import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[3])
)
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api.services.feature_engineering import build_forecast_features
from forecasting.base import QuantileForecast
from forecasting.chronos_forecaster import ChronosForecaster
from forecasting.conformal_calibrator import ConformalCalibrator
from forecasting.ensemble_router import EnsembleRouter
from forecasting.lgbm_quantile_forecaster import LGBMQuantileForecaster
from forecasting.residual_adapter import CovariateResidualAdapter
from forecasting.timesfm_forecaster import TimesFMForecaster

REGISTRY_PATH = PROJECT_ROOT / "models" / "registry" / "model_registry.json"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "f12_retail_demand_dataset.parquet"
LGBM_V3_PATH = PROJECT_ROOT / "models" / "forecasting" / "lgbm_quantile_v3.pkl"
ADAPTER_PATH = PROJECT_ROOT / "models" / "adapters" / "foundation_covariate_adapter.pkl"
CALIBRATOR_PATH = PROJECT_ROOT / "models" / "adapters" / "conformal_calibrator.json"


def load_active_model():
    """Load the legacy/active point or quantile LightGBM model selected by model_registry.json."""
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(f"Model registry not found: {REGISTRY_PATH}")

    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    active_model_name = registry.get("active_model")
    models = registry.get("models", {})
    if not active_model_name:
        raise ValueError("Registry does not specify an active model.")
    if active_model_name not in models:
        raise ValueError(f"Active model '{active_model_name}' is not registered.")

    model_info = models[active_model_name]
    model_path = Path(model_info["path"])
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Active model artifact not found: {model_path}")

    with open(model_path, "rb") as f:
        loaded = pickle.load(f)

    return loaded, active_model_name, model_path, model_info.get("status", "unknown")


class _LegacyPointWrapper:
    """Wraps legacy V1/V2 point LightGBM models into the QuantileForecast interface."""

    def __init__(self, lgbm_model: Any, model_id: str):
        self.model = lgbm_model
        self.model_id = model_id

    def predict_quantiles(
        self,
        series_df: pd.DataFrame,
        store_nbr: int,
        family: str,
        start_date: str,
        horizon: int = 16,
        onpromotion: int = 0,
        external_signals: Optional[pd.DataFrame] = None,
    ) -> QuantileForecast:
        start_ts = pd.to_datetime(start_date).normalize()
        work = series_df[
            (series_df["store_nbr"] == store_nbr) & (series_df["family"] == family)
        ].sort_values("date").copy()
        if work.empty:
            raise ValueError("Store and product family combination not found.")

        horizon_dates = []
        q10_l, q50_l, q90_l = [], [], []
        hist_std = float(work["unit_sales"].tail(28).std() or 1.0)

        for step in range(horizon):
            dt = start_ts + pd.Timedelta(days=step)
            X = build_forecast_features(
                data=work,
                model=self.model,
                store_nbr=store_nbr,
                family=family,
                forecast_date=dt.strftime("%Y-%m-%d"),
                onpromotion=onpromotion,
            )
            pred = max(0.0, float(self.model.predict(X)[0]))
            spread = max(0.5, 1.2816 * hist_std)
            horizon_dates.append(dt.strftime("%Y-%m-%d"))
            q50_l.append(pred)
            q10_l.append(max(0.0, pred - spread))
            q90_l.append(pred + spread)

            # Append step prediction for recursive multi-horizon steps
            next_row = work.iloc[-1].copy()
            next_row["date"] = dt
            next_row["unit_sales"] = pred
            next_row["onpromotion"] = onpromotion
            work = pd.concat([work, pd.DataFrame([next_row])], ignore_index=True)

        return QuantileForecast(
            store_nbr=store_nbr,
            family=family,
            horizon_dates=horizon_dates,
            point=list(q50_l),
            q10=q10_l,
            q50=q50_l,
            q90=q90_l,
            model_id=self.model_id,
            metadata={"legacy_point_fallback": True},
        ).enforce_monotonicity()


data = pd.read_parquet(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])
# Pre-index by (store_nbr, family) for O(1) slice lookups under concurrent API load
_SERIES_INDEX: Dict[tuple, pd.DataFrame] = {
    (int(s), str(f)): grp.sort_values("date").reset_index(drop=True)
    for (s, f), grp in data.groupby(["store_nbr", "family"], observed=True)
}


def get_series_slice(store_nbr: int, family: str) -> pd.DataFrame:
    sub = _SERIES_INDEX.get((int(store_nbr), str(family)))
    if sub is None or sub.empty:
        raise ValueError("Store and product family combination not found.")
    return sub

_EXTERNAL_SIGNALS: Optional[pd.DataFrame] = None
_ROUTER: Optional[EnsembleRouter] = None
model, MODEL_NAME, MODEL_PATH, MODEL_STATUS = load_active_model()


def get_external_signals() -> Optional[pd.DataFrame]:
    global _EXTERNAL_SIGNALS
    if _EXTERNAL_SIGNALS is not None:
        return _EXTERNAL_SIGNALS
    sig_path = PROJECT_ROOT / "data" / "processed" / "external_signals_daily.parquet"
    if sig_path.exists():
        df_sig = pd.read_parquet(sig_path)
        df_sig["date"] = pd.to_datetime(df_sig["date"])
        _EXTERNAL_SIGNALS = df_sig
    return _EXTERNAL_SIGNALS


def _build_router() -> EnsembleRouter:
    global model, MODEL_NAME, MODEL_PATH, MODEL_STATUS
    loaded_art, active_name, active_path, active_status = load_active_model()
    MODEL_NAME = active_name
    MODEL_PATH = active_path
    MODEL_STATUS = active_status

    forecasters: Dict[str, Any] = {}
    if isinstance(loaded_art, dict) and "models" in loaded_art and "q50" in loaded_art["models"]:
        lgbm_forecaster = LGBMQuantileForecaster(
            model_id=loaded_art.get("model_id", active_name),
            models=loaded_art["models"],
            categories_map=loaded_art["categories_map"],
            feature_names=loaded_art["feature_names"],
        )
        model = loaded_art["models"]["q50"]
        forecasters["lightgbm"] = lgbm_forecaster
    elif LGBM_V3_PATH.exists():
        lgbm_forecaster = LGBMQuantileForecaster.load(LGBM_V3_PATH)
        model = loaded_art if hasattr(loaded_art, "feature_name_") else lgbm_forecaster.models["q50"]
        forecasters["lightgbm"] = lgbm_forecaster
    else:
        model = loaded_art
        forecasters["lightgbm"] = _LegacyPointWrapper(loaded_art, active_name)

    forecasters["timesfm"] = TimesFMForecaster()
    forecasters["chronos"] = ChronosForecaster()

    adapter = None
    if ADAPTER_PATH.exists():
        try:
            adapter = CovariateResidualAdapter.load(ADAPTER_PATH)
        except Exception:
            adapter = None

    calibrator = ConformalCalibrator()
    if CALIBRATOR_PATH.exists():
        try:
            with open(CALIBRATOR_PATH, "r", encoding="utf-8") as f:
                calibrator = ConformalCalibrator.from_dict(json.load(f))
        except Exception:
            calibrator = ConformalCalibrator()

    weights = {"timesfm": 0.40, "chronos": 0.30, "lightgbm": 0.30}
    if REGISTRY_PATH.exists():
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                reg = json.load(f)
            if "ensemble_weights" in reg:
                weights = reg["ensemble_weights"]
        except Exception:
            pass

    return EnsembleRouter(
        forecasters=forecasters,
        weights=weights,
        adapter=adapter,
        calibrator=calibrator,
    )


def get_router() -> EnsembleRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = _build_router()
    return _ROUTER


def reload_models() -> Dict[str, Any]:
    global _ROUTER, _EXTERNAL_SIGNALS
    _EXTERNAL_SIGNALS = None
    _ROUTER = _build_router()
    return {
        "model": MODEL_NAME,
        "model_status": MODEL_STATUS,
        "available_models": _ROUTER.available_models(),
    }


def get_active_legacy_model():
    return model, MODEL_NAME, MODEL_PATH, MODEL_STATUS


def forecast_demand(
    store_nbr: int,
    family: str,
    forecast_date: str,
    onpromotion: int = 0,
    horizon: int = 1,
    model_name: str = "ensemble",
) -> Dict[str, Any]:
    router = get_router()
    ext = get_external_signals()
    series_slice = get_series_slice(store_nbr, family)
    fc = router.predict(
        series_df=series_slice,
        store_nbr=store_nbr,
        family=family,
        start_date=forecast_date,
        horizon=horizon,
        onpromotion=onpromotion,
        model_name=model_name,
        external_signals=ext,
    )

    forecasts = [
        {
            "date": dt,
            "point": round(pt, 4),
            "q10": round(lo, 4),
            "q50": round(med, 4),
            "q90": round(hi, 4),
        }
        for dt, pt, lo, med, hi in zip(
            fc.horizon_dates, fc.point, fc.q10, fc.q50, fc.q90
        )
    ]

    return {
        "store_nbr": store_nbr,
        "family": family,
        "forecast_date": fc.horizon_dates[0],
        "horizon": len(forecasts),
        "model_used": fc.model_id,
        "available_models": ["ensemble", *router.available_models()],
        "predicted_sales": round(fc.q50[0], 4),
        "q10": round(fc.q10[0], 4),
        "q50": round(fc.q50[0], 4),
        "q90": round(fc.q90[0], 4),
        "onpromotion": onpromotion,
        "forecasts": forecasts,
        "metadata": fc.metadata,
    }


def get_historical_demand(
    store_nbr: int,
    family: str,
    end_date: str,
    days: int = 30,
):
    """Return actual historical demand for a store-family series."""
    end = pd.to_datetime(end_date)

    series = get_series_slice(store_nbr, family)
    series = series[series["date"] < end]
    if series.empty:
        raise ValueError("No historical data available before the specified date.")

    history = series.tail(days)
    records = []
    for _, row in history.iterrows():
        records.append(
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "actual_sales": float(row["unit_sales"]),
                "onpromotion": int(row["onpromotion"]) if pd.notna(row["onpromotion"]) else 0,
                "is_imputed": bool(row["is_imputed"]) if "is_imputed" in row.index else False,
            }
        )

    return {
        "store_nbr": store_nbr,
        "family": family,
        "start_date": records[0]["date"],
        "end_date": records[-1]["date"],
        "days_returned": len(records),
        "records": records,
    }
