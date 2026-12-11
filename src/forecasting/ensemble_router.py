from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.forecasting.base import BaseForecaster, QuantileForecast
from src.forecasting.conformal_calibrator import ConformalCalibrator
from src.forecasting.residual_adapter import CovariateResidualAdapter


class EnsembleRouter:
    """
    Unified forecasting router supporting individual foundation/tabular models
    ('timesfm', 'chronos', 'lightgbm') and weighted quantile ensembling ('ensemble').
    Applies covariate residual adaptation and conformal interval calibration.
    """

    def __init__(
        self,
        forecasters: Optional[Dict[str, BaseForecaster]] = None,
        weights: Optional[Dict[str, float]] = None,
        adapter: Optional[CovariateResidualAdapter] = None,
        calibrator: Optional[ConformalCalibrator] = None,
    ):
        self.forecasters: Dict[str, BaseForecaster] = forecasters or {}
        self.weights: Dict[str, float] = weights or {}
        self.adapter: Optional[CovariateResidualAdapter] = adapter
        self.calibrator: ConformalCalibrator = calibrator or ConformalCalibrator()
        self._normalize_weights()

    def _normalize_weights(self) -> None:
        if not self.forecasters:
            self.weights = {}
            return
        raw = {k: max(0.0, float(self.weights.get(k, 1.0))) for k in self.forecasters}
        total = sum(raw.values())
        if total <= 0:
            equal = 1.0 / len(self.forecasters)
            self.weights = {k: equal for k in self.forecasters}
        else:
            self.weights = {k: v / total for k, v in raw.items()}

    def update_weights_from_wape(self, wape_by_model: Dict[str, float]) -> Dict[str, float]:
        inv = {}
        for name in self.forecasters:
            w = float(wape_by_model.get(name, 20.0))
            inv[name] = 1.0 / max(1.0, w)
        total = sum(inv.values())
        self.weights = {k: v / total for k, v in inv.items()} if total > 0 else {}
        return dict(self.weights)

    def _build_future_covariates(
        self,
        series_df: pd.DataFrame,
        store_nbr: int,
        family: str,
        horizon_dates: List[str],
        onpromotion: int,
        external_signals: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        sub = series_df[
            (series_df["store_nbr"] == store_nbr) & (series_df["family"] == family)
        ].sort_values("date")
        latest = sub.iloc[-1] if not sub.empty else pd.Series(dtype=object)
        city = str(latest["city"]) if "city" in latest.index else ""

        ext_map: Dict[str, Dict[str, float]] = {}
        if external_signals is not None and not external_signals.empty and city:
            c_ext = external_signals[external_signals["city"] == city]
            for r in c_ext.itertuples(index=False):
                d_str = pd.to_datetime(r.date).strftime("%Y-%m-%d")
                ext_map[d_str] = {
                    "weather_temp_anomaly_lag1": float(getattr(r, "weather_temp_anomaly_lag1", 0.0)),
                    "weather_heavy_rain_lag1": float(getattr(r, "weather_heavy_rain_lag1", 0.0)),
                    "news_tone_lag1": float(getattr(r, "news_tone_lag1", 0.0)),
                    "search_interest_lag1": float(getattr(r, "search_interest_lag1", 0.0)),
                }

        rows = []
        for d_str in horizon_dates:
            dt = pd.to_datetime(d_str)
            ext = ext_map.get(d_str, {})
            rows.append(
                {
                    "onpromotion": int(onpromotion),
                    "day_of_week": dt.dayofweek,
                    "is_weekend": int(dt.dayofweek >= 5),
                    "is_month_start": int(dt.is_month_start),
                    "is_month_end": int(dt.is_month_end),
                    "has_holiday": float(latest.get("has_holiday", 0.0)) if not latest.empty else 0.0,
                    "has_event": float(latest.get("has_event", 0.0)) if not latest.empty else 0.0,
                    "dcoilwtico": float(latest.get("dcoilwtico", 0.0)) if not latest.empty else 0.0,
                    "weather_temp_anomaly_lag1": ext.get("weather_temp_anomaly_lag1", 0.0),
                    "weather_heavy_rain_lag1": ext.get("weather_heavy_rain_lag1", 0.0),
                    "news_tone_lag1": ext.get("news_tone_lag1", 0.0),
                    "search_interest_lag1": ext.get("search_interest_lag1", 0.0),
                }
            )
        return pd.DataFrame(rows)

    def _apply_adapter_and_calibration(
        self,
        forecast: QuantileForecast,
        series_df: pd.DataFrame,
        onpromotion: int,
        external_signals: Optional[pd.DataFrame],
        apply_adapter: bool = True,
    ) -> QuantileForecast:
        adj = np.zeros(len(forecast.horizon_dates), dtype=float)
        if apply_adapter and self.adapter is not None and self.adapter.is_fitted:
            cov_df = self._build_future_covariates(
                series_df=series_df,
                store_nbr=forecast.store_nbr,
                family=forecast.family,
                horizon_dates=forecast.horizon_dates,
                onpromotion=onpromotion,
                external_signals=external_signals,
            )
            adj = self.adapter.predict_adjustment(cov_df)
            forecast.metadata["adapter_applied"] = True
            forecast.metadata["adapter_mean_adjustment"] = float(np.mean(adj))
        else:
            forecast.metadata["adapter_applied"] = False

        q10 = np.asarray(forecast.q10, dtype=float) + adj
        q50 = np.asarray(forecast.q50, dtype=float) + adj
        q90 = np.asarray(forecast.q90, dtype=float) + adj

        cal_q10, cal_q50, cal_q90 = self.calibrator.calibrate(q10, q50, q90)
        forecast.q10 = cal_q10.tolist()
        forecast.q50 = cal_q50.tolist()
        forecast.q90 = cal_q90.tolist()
        forecast.point = cal_q50.tolist()
        forecast.metadata["conformal_calibrated"] = self.calibrator.sample_count > 0
        return forecast.enforce_monotonicity()

    def available_models(self) -> List[str]:
        return list(self.forecasters.keys())

    def predict(
        self,
        series_df: pd.DataFrame,
        store_nbr: int,
        family: str,
        start_date: str,
        horizon: int = 16,
        onpromotion: int = 0,
        model_name: str = "ensemble",
        external_signals: Optional[pd.DataFrame] = None,
    ) -> QuantileForecast:
        req = (model_name or "ensemble").lower().strip()
        if req in ("auto", "ensemble"):
            if not self.forecasters:
                raise RuntimeError("No forecasting models are loaded in EnsembleRouter.")
            component_outputs: Dict[str, QuantileForecast] = {}
            for key, model in self.forecasters.items():
                try:
                    fc = model.predict_quantiles(
                        series_df=series_df,
                        store_nbr=store_nbr,
                        family=family,
                        start_date=start_date,
                        horizon=horizon,
                        onpromotion=onpromotion,
                        external_signals=external_signals,
                    )
                    is_foundation = key in ("timesfm", "chronos")
                    fc = self._apply_adapter_and_calibration(
                        fc,
                        series_df=series_df,
                        onpromotion=onpromotion,
                        external_signals=external_signals,
                        apply_adapter=is_foundation,
                    )
                    if not (
                        np.all(np.isfinite(fc.q10))
                        and np.all(np.isfinite(fc.q50))
                        and np.all(np.isfinite(fc.q90))
                    ):
                        continue
                    component_outputs[key] = fc
                except ValueError:
                    raise
                except Exception:
                    continue

            if not component_outputs:
                raise RuntimeError("All ensemble component forecasters failed.")

            active_w = {k: self.weights.get(k, 1.0) for k in component_outputs}
            tot = sum(active_w.values())
            norm_w = {k: v / tot for k, v in active_w.items()}

            first = next(iter(component_outputs.values()))
            h_len = len(first.horizon_dates)
            q10_sum = np.zeros(h_len, dtype=float)
            q50_sum = np.zeros(h_len, dtype=float)
            q90_sum = np.zeros(h_len, dtype=float)

            for k, fc in component_outputs.items():
                w = norm_w[k]
                q10_sum += w * np.asarray(fc.q10, dtype=float)
                q50_sum += w * np.asarray(fc.q50, dtype=float)
                q90_sum += w * np.asarray(fc.q90, dtype=float)

            return QuantileForecast(
                store_nbr=store_nbr,
                family=family,
                horizon_dates=first.horizon_dates,
                point=q50_sum.tolist(),
                q10=q10_sum.tolist(),
                q50=q50_sum.tolist(),
                q90=q90_sum.tolist(),
                model_id="ensemble_champion",
                metadata={
                    "components": list(component_outputs.keys()),
                    "weights": norm_w,
                    "conformal_calibrated": self.calibrator.sample_count > 0,
                },
            ).enforce_monotonicity()

        aliases = {
            "timesfm": "timesfm",
            "timesfm_2p5": "timesfm",
            "chronos": "chronos",
            "chronos_bolt": "chronos",
            "lightgbm": "lightgbm",
            "lgbm": "lightgbm",
            "lgbm_quantile_v3": "lightgbm",
        }
        resolved = aliases.get(req, req)
        if resolved not in self.forecasters:
            raise ValueError(
                f"Requested model '{model_name}' is not available. Loaded: {self.available_models()}"
            )

        fc = self.forecasters[resolved].predict_quantiles(
            series_df=series_df,
            store_nbr=store_nbr,
            family=family,
            start_date=start_date,
            horizon=horizon,
            onpromotion=onpromotion,
            external_signals=external_signals,
        )
        return self._apply_adapter_and_calibration(
            fc,
            series_df=series_df,
            onpromotion=onpromotion,
            external_signals=external_signals,
            apply_adapter=resolved in ("timesfm", "chronos"),
        )
