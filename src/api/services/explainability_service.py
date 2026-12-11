from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[3])
)
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from explainability.explainability_engine import (
    create_shap_explainer,
    explain_foundation_context_and_covariates,
    explain_prediction,
    get_shap_global_importance,
)
from api.services.feature_engineering import build_forecast_features
from forecasting.lgbm_quantile_forecaster import CATEGORICAL_COLUMNS, prepare_training_frame


def _get_active_state():
    from api.services import forecast_service

    return forecast_service


@lru_cache(maxsize=4)
def _get_cached_explainer(model_key: str, model_obj: Any):
    return create_shap_explainer(model_obj)


def _select_shap_model_and_features(
    store_nbr: int,
    family: str,
    forecast_date: str,
    onpromotion: int,
):
    fs = _get_active_state()
    router = fs.get_router()
    ext_df = fs.get_external_signals()

    # Prefer LightGBM Quantile V3 (full 38-feature set including oil, holidays, weather, news, search)
    if "lgbm_quantile" in router.forecasters or "lightgbm" in router.forecasters:
        lgbm_q = router.forecasters.get("lightgbm")
        if hasattr(lgbm_q, "models") and "q50" in lgbm_q.models:
            start_ts = pd.to_datetime(forecast_date).normalize()
            series = fs.get_series_slice(store_nbr, family)
            history = series[series["date"] < start_ts]
            if len(history) < 28:
                raise ValueError("Insufficient historical data for forecasting.")

            latest = history.iloc[-1]
            city = str(latest["city"]) if "city" in latest.index else ""
            ext_row = {}
            if ext_df is not None and not ext_df.empty and city:
                m = ext_df[
                    (ext_df["city"] == city)
                    & (pd.to_datetime(ext_df["date"]).dt.normalize() == start_ts)
                ]
                if not m.empty:
                    ext_row = m.iloc[0].to_dict()

            X = lgbm_q.build_step_features(
                sales_buffer=history["unit_sales"].to_numpy(dtype=float).tolist(),
                latest_row=latest,
                target_date=start_ts,
                store_nbr=store_nbr,
                family=family,
                onpromotion=onpromotion,
                ext_row=ext_row,
            )
            return lgbm_q.models["q50"], lgbm_q.model_id, X, list(lgbm_q.feature_names)

    # Fallback to active registry LightGBM V1/V2 model
    model, model_name, _, _ = fs.get_active_legacy_model()
    series_slice = fs.get_series_slice(store_nbr, family)
    X = build_forecast_features(
        data=series_slice,
        model=model,
        store_nbr=store_nbr,
        family=family,
        forecast_date=forecast_date,
        onpromotion=onpromotion,
    )
    return model, model_name, X, list(model.feature_name_)


def get_prediction_explanation(
    store_nbr: int,
    family: str,
    forecast_date: str,
    onpromotion: int = 0,
    model_name: str = "lightgbm",
) -> Dict[str, Any]:
    fs = _get_active_state()
    req = (model_name or "lightgbm").lower().strip()

    if req in ("timesfm", "timesfm_2p5", "chronos", "chronos_bolt"):
        router = fs.get_router()
        key = "timesfm" if "timesfm" in req else "chronos"
        if key not in router.forecasters:
            raise ValueError(f"Foundation model '{model_name}' is not currently loaded.")
        series_slice = fs.get_series_slice(store_nbr, family)
        return explain_foundation_context_and_covariates(
            forecaster=router.forecasters[key],
            series_df=series_slice,
            store_nbr=store_nbr,
            family=family,
            forecast_date=forecast_date,
            onpromotion=onpromotion,
            external_signals=fs.get_external_signals(),
            adapter=router.adapter,
        )

    shap_model, resolved_id, X, feature_names = _select_shap_model_and_features(
        store_nbr=store_nbr,
        family=family,
        forecast_date=forecast_date,
        onpromotion=onpromotion,
    )
    explainer = _get_cached_explainer(resolved_id, shap_model)
    result = explain_prediction(explainer, shap_model, X)
    shap_values = result["shap_values"]

    contributions = pd.DataFrame(
        {"feature": feature_names, "shap_value": shap_values.values[0]}
    )
    contributions["abs_shap"] = contributions["shap_value"].abs()
    contributions = contributions.sort_values("abs_shap", ascending=False)

    return {
        "store_nbr": store_nbr,
        "family": family,
        "forecast_date": pd.to_datetime(forecast_date).strftime("%Y-%m-%d"),
        "model_used": resolved_id,
        "method": "SHAP TreeExplainer",
        "prediction": float(result["predictions"][0]),
        "base_value": float(np.array(result["base_values"]).flatten()[0]),
        "top_features": contributions.head(10)[["feature", "shap_value"]].to_dict(
            orient="records"
        ),
    }


def _compute_global_shap_for_slice(
    shap_model: Any,
    model_key: str,
    feature_names: list[str],
    categories_map: Optional[dict],
    slice_df: pd.DataFrame,
    ext_df: Optional[pd.DataFrame],
    sample_n: int = 500,
) -> Dict[str, Any]:
    fe = prepare_training_frame(slice_df, external_signals=ext_df)
    if fe.empty:
        return {"sample_size": 0, "feature_count": 0, "importance": []}

    X = fe[feature_names].sample(min(sample_n, len(fe)), random_state=42).copy()
    if categories_map:
        for col in CATEGORICAL_COLUMNS:
            if col in X.columns and col in categories_map:
                X[col] = pd.Categorical(X[col], categories=categories_map[col])
    else:
        saved_categories = shap_model.booster_.pandas_categorical
        for col, cats in zip(CATEGORICAL_COLUMNS, saved_categories):
            if col in X.columns:
                X[col] = pd.Categorical(X[col], categories=cats)

    explainer = _get_cached_explainer(model_key, shap_model)
    shap_result = explainer(X)
    importance = get_shap_global_importance(shap_result, feature_names)
    return {
        "sample_size": int(len(X)),
        "feature_count": int(min(12, len(importance))),
        "importance": importance.head(12).to_dict(orient="records"),
    }


@lru_cache(maxsize=4)
def _cached_global_explanations(model_key: str) -> Dict[str, Any]:
    fs = _get_active_state()
    router = fs.get_router()
    ext_df = fs.get_external_signals()

    lgbm_q = router.forecasters.get("lightgbm")
    if lgbm_q is not None and hasattr(lgbm_q, "models") and "q50" in lgbm_q.models:
        shap_model = lgbm_q.models["q50"]
        feature_names = list(lgbm_q.feature_names)
        categories_map = lgbm_q.categories_map
        resolved_id = lgbm_q.model_id
    else:
        shap_model, resolved_id, _, _ = fs.get_active_legacy_model()
        feature_names = list(shap_model.feature_name_)
        categories_map = None

    max_dt = fs.data["date"].max()
    # Recent post-drift window (last 60 days) vs earlier baseline window
    recent_slice = fs.data[fs.data["date"] >= (max_dt - pd.Timedelta(days=60))].copy()
    baseline_slice = fs.data[
        (fs.data["date"] >= (max_dt - pd.Timedelta(days=150)))
        & (fs.data["date"] < (max_dt - pd.Timedelta(days=60)))
    ].copy()

    recent_res = _compute_global_shap_for_slice(
        shap_model, resolved_id, feature_names, categories_map, recent_slice, ext_df, sample_n=600
    )
    baseline_res = _compute_global_shap_for_slice(
        shap_model, resolved_id, feature_names, categories_map, baseline_slice, ext_df, sample_n=400
    )

    base_map = {r["feature"]: r["mean_abs_shap"] for r in baseline_res["importance"]}
    regime_shift = []
    for item in recent_res["importance"]:
        feat = item["feature"]
        curr_val = float(item["mean_abs_shap"])
        prev_val = float(base_map.get(feat, curr_val))
        regime_shift.append(
            {
                "feature": feat,
                "recent_importance": round(curr_val, 4),
                "baseline_importance": round(prev_val, 4),
                "delta": round(curr_val - prev_val, 4),
            }
        )

    return {
        "model_used": resolved_id,
        "sample_size": recent_res["sample_size"],
        "feature_count": recent_res["feature_count"],
        "importance": recent_res["importance"],
        "regime_shift": regime_shift,
    }


def get_global_explanations() -> Dict[str, Any]:
    fs = _get_active_state()
    router = fs.get_router()
    lgbm_q = router.forecasters.get("lightgbm")
    key = lgbm_q.model_id if lgbm_q is not None else fs.get_active_legacy_model()[1]
    return _cached_global_explanations(key)
