from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import shap


def get_feature_importance(model):
    features = model.feature_name_
    importance = model.feature_importances_

    result = pd.DataFrame({
        "feature": features,
        "importance": importance
    })

    return result.sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)


def create_shap_explainer(model):
    return shap.TreeExplainer(model)


def explain_prediction(explainer, model, X):
    shap_values = explainer(X)

    predictions = np.maximum(0.0, model.predict(X))

    return {
        "shap_values": shap_values,
        "predictions": predictions,
        "base_values": shap_values.base_values
    }


def get_shap_global_importance(shap_values, feature_names):
    result = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(
            shap_values.values
        ).mean(axis=0)
    })

    return result.sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)


def explain_foundation_context_and_covariates(
    forecaster: Any,
    series_df: pd.DataFrame,
    store_nbr: int,
    family: str,
    forecast_date: str,
    onpromotion: int = 0,
    external_signals: Optional[pd.DataFrame] = None,
    adapter: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Model-agnostic occlusion & covariate perturbation attribution for foundation
    time-series models (TimesFM 2.5 / Chronos-Bolt) + CovariateResidualAdapter.
    Measures how recent 7d level, weekly seasonality, 28d trend, and external
    covariates contribute to the Q50 forecast and Q10-Q90 uncertainty width.
    """
    start_ts = pd.to_datetime(forecast_date).normalize()
    sub = series_df[
        (series_df["store_nbr"] == store_nbr)
        & (series_df["family"] == family)
        & (pd.to_datetime(series_df["date"]) < start_ts)
    ].sort_values("date").copy()

    if sub.empty:
        raise ValueError("Store and product family combination not found.")
    if len(sub) < 28:
        raise ValueError("Insufficient historical data for forecasting.")

    base_fc = forecaster.predict_quantiles(
        series_df=series_df,
        store_nbr=store_nbr,
        family=family,
        start_date=forecast_date,
        horizon=1,
        onpromotion=onpromotion,
        external_signals=external_signals,
    )
    base_q50 = float(base_fc.q50[0])
    base_width = float(base_fc.q90[0] - base_fc.q10[0])
    hist_mean = float(sub["unit_sales"].tail(512).mean())

    contributions: List[Dict[str, Any]] = []

    # Perturb contiguous context segments back to historical mean to isolate temporal drivers
    windows = [
        ("recent_7d_momentum", 7),
        ("prior_week_seasonality_8_14d", 14),
        ("monthly_baseline_15_28d", 28),
    ]
    prev_tail = 0
    for label, tail_n in windows:
        mod_sub = sub.copy()
        idx_slice = mod_sub.index[-tail_n : (None if prev_tail == 0 else -prev_tail)]
        mod_sub.loc[idx_slice, "unit_sales"] = hist_mean
        other_rows = series_df[
            ~((series_df["store_nbr"] == store_nbr) & (series_df["family"] == family) & (pd.to_datetime(series_df["date"]) < start_ts))
        ]
        # Only pass the modified series for speed
        mod_fc = forecaster.predict_quantiles(
            series_df=mod_sub,
            store_nbr=store_nbr,
            family=family,
            start_date=forecast_date,
            horizon=1,
            onpromotion=onpromotion,
            external_signals=external_signals,
        )
        delta_q50 = base_q50 - float(mod_fc.q50[0])
        delta_width = base_width - float(mod_fc.q90[0] - mod_fc.q10[0])
        contributions.append(
            {
                "feature": label,
                "shap_value": round(delta_q50, 4),
                "uncertainty_impact": round(delta_width, 4),
            }
        )
        prev_tail = tail_n

    # Add covariate residual adapter feature contributions (promos, holidays, weather, news, search)
    adapter_adj = 0.0
    if adapter is not None and getattr(adapter, "is_fitted", False):
        latest = sub.iloc[-1]
        city = str(latest["city"]) if "city" in latest.index else ""
        ext_vals: Dict[str, float] = {}
        if external_signals is not None and not external_signals.empty and city:
            c_ext = external_signals[
                (external_signals["city"] == city)
                & (pd.to_datetime(external_signals["date"]).dt.normalize() == start_ts)
            ]
            if not c_ext.empty:
                r0 = c_ext.iloc[0]
                ext_vals = {
                    "weather_temp_anomaly_lag1": float(r0.get("weather_temp_anomaly_lag1", 0.0)),
                    "weather_heavy_rain_lag1": float(r0.get("weather_heavy_rain_lag1", 0.0)),
                    "news_tone_lag1": float(r0.get("news_tone_lag1", 0.0)),
                    "search_interest_lag1": float(r0.get("search_interest_lag1", 0.0)),
                }

        cov_row = pd.DataFrame(
            [
                {
                    "onpromotion": int(onpromotion),
                    "day_of_week": start_ts.dayofweek,
                    "is_weekend": int(start_ts.dayofweek >= 5),
                    "is_month_start": int(start_ts.is_month_start),
                    "is_month_end": int(start_ts.is_month_end),
                    "has_holiday": float(latest.get("has_holiday", 0.0)),
                    "has_event": float(latest.get("has_event", 0.0)),
                    "dcoilwtico": float(latest.get("dcoilwtico", 0.0)),
                    **ext_vals,
                }
            ]
        )
        adapter_adj = float(adapter.predict_adjustment(cov_row)[0])
        for feat, val in adapter.feature_contributions(cov_row).items():
            contributions.append(
                {
                    "feature": f"adapter_{feat}",
                    "shap_value": round(float(val), 4),
                    "uncertainty_impact": 0.0,
                }
            )

    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    final_q50 = max(0.0, base_q50 + adapter_adj)
    final_q10 = max(0.0, float(base_fc.q10[0]) + adapter_adj)
    final_q90 = max(final_q50, float(base_fc.q90[0]) + adapter_adj)

    return {
        "store_nbr": store_nbr,
        "family": family,
        "forecast_date": start_ts.strftime("%Y-%m-%d"),
        "model_used": getattr(forecaster, "model_id", "foundation"),
        "method": "Foundation Context Occlusion + Covariate Adapter Attribution",
        "prediction": round(final_q50, 4),
        "q10": round(final_q10, 4),
        "q50": round(final_q50, 4),
        "q90": round(final_q90, 4),
        "base_value": round(hist_mean, 4),
        "top_features": contributions[:10],
    }
