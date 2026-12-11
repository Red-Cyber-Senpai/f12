from pathlib import Path
from typing import Any, List, Optional
import numpy as np
import pandas as pd

from src.forecasting.base import QuantileForecast


class TimesFMForecaster:
    """
    Wrapper around Google TimesFM 2.5 (200M PyTorch) supporting lazy loading,
    CPU/MPS execution (no CUDA required), and native quantile outputs (Q10/Q50/Q90).
    """

    def __init__(
        self,
        model_id: str = "timesfm_2p5",
        repo_id: str = "google/timesfm-2.5-200m-pytorch",
        max_context: int = 512,
        max_horizon: int = 16,
    ):
        self.model_id = model_id
        self.repo_id = repo_id
        self.max_context = max_context
        self.max_horizon = max_horizon
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        import os
        import torch
        import timesfm

        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        token_arg = os.environ.get("HF_TOKEN") or False

        torch.set_float32_matmul_precision("high")
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            self.repo_id, token=token_arg
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=self.max_context,
                max_horizon=self.max_horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        self._model = model
        return self._model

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
        if horizon < 1 or horizon > self.max_horizon:
            raise ValueError(f"Horizon must be between 1 and {self.max_horizon}.")

        start_ts = pd.to_datetime(start_date).normalize()
        series = series_df[
            (series_df["store_nbr"] == store_nbr)
            & (series_df["family"] == family)
        ]
        if series.empty:
            raise ValueError("Store and product family combination not found.")

        history = series[pd.to_datetime(series["date"]) < start_ts].sort_values("date")
        if len(history) < 28:
            raise ValueError("Insufficient historical data for forecasting.")

        context = np.nan_to_num(
            history["unit_sales"].tail(self.max_context).to_numpy(dtype=np.float32),
            nan=0.0,
        )
        # Guard against zero-variance inputs causing NaN under normalize_inputs=True
        if float(np.std(context)) < 1e-6:
            base_val = max(0.0, float(np.mean(context)))
            horizon_dates = [
                (start_ts + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
                for i in range(horizon)
            ]
            return QuantileForecast(
                store_nbr=store_nbr,
                family=family,
                horizon_dates=horizon_dates,
                point=[base_val] * horizon,
                q10=[max(0.0, base_val * 0.5)] * horizon,
                q50=[base_val] * horizon,
                q90=[max(0.5, base_val * 1.5)] * horizon,
                model_id=self.model_id,
                metadata={"repo_id": self.repo_id, "constant_series_guard": True},
            ).enforce_monotonicity()

        model = self._ensure_loaded()
        point_out, quant_out = model.forecast(horizon=horizon, inputs=[context])

        point_arr = np.asarray(point_out[0][:horizon], dtype=float)
        q_arr = np.asarray(quant_out[0][:horizon], dtype=float)
        if not np.all(np.isfinite(point_arr)) or not np.all(np.isfinite(q_arr)):
            base_val = max(0.0, float(np.mean(context[-28:])))
            std_val = max(0.5, float(np.std(context[-28:])))
            point_arr = np.full(horizon, base_val, dtype=float)
            q10 = np.maximum(0.0, point_arr - 1.28 * std_val)
            q50 = point_arr
            q90 = point_arr + 1.28 * std_val
        # TimesFM 2.5 quantile head returns 10 columns: [mean, q10, q20, ..., q90]
        elif q_arr.ndim == 2 and q_arr.shape[1] >= 10:
            q10 = q_arr[:, 1]
            q50 = q_arr[:, 5]
            q90 = q_arr[:, 9]
        elif q_arr.ndim == 2 and q_arr.shape[1] >= 3:
            q10 = q_arr[:, 0]
            q50 = q_arr[:, q_arr.shape[1] // 2]
            q90 = q_arr[:, -1]
        else:
            q50 = point_arr
            spread = np.maximum(1.0, 0.25 * np.abs(q50))
            q10 = np.maximum(0.0, q50 - spread)
            q90 = q50 + spread

        horizon_dates: List[str] = [
            (start_ts + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(horizon)
        ]
        return QuantileForecast(
            store_nbr=store_nbr,
            family=family,
            horizon_dates=horizon_dates,
            point=point_arr.tolist(),
            q10=q10.tolist(),
            q50=q50.tolist(),
            q90=q90.tolist(),
            model_id=self.model_id,
            metadata={
                "repo_id": self.repo_id,
                "context_length": int(len(context)),
                "foundation_model": True,
            },
        ).enforce_monotonicity()
