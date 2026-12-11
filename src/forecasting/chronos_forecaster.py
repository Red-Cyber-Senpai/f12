from typing import Any, List, Optional
import numpy as np
import pandas as pd

from src.forecasting.base import QuantileForecast


class ChronosForecaster:
    """
    Wrapper around Amazon Chronos-Bolt (chronos-bolt-small) for fast,
    cross-architecture CPU/MPS probabilistic forecasting (Q10/Q50/Q90).
    """

    def __init__(
        self,
        model_id: str = "chronos_bolt",
        repo_id: str = "amazon/chronos-bolt-small",
        max_context: int = 512,
        max_horizon: int = 16,
    ):
        self.model_id = model_id
        self.repo_id = repo_id
        self.max_context = max_context
        self.max_horizon = max_horizon
        self._pipeline: Any = None

    def _ensure_loaded(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        import os
        import torch
        from chronos import BaseChronosPipeline

        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        token_arg = os.environ.get("HF_TOKEN") or False

        device = (
            "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
        self._pipeline = BaseChronosPipeline.from_pretrained(
            self.repo_id,
            device_map=device,
            torch_dtype=torch.float32,
            token=token_arg,
        )
        return self._pipeline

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

        import torch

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

        context_arr = np.nan_to_num(
            history["unit_sales"].tail(self.max_context).to_numpy(dtype=np.float32),
            nan=0.0,
        )
        if float(np.std(context_arr)) < 1e-6:
            base_val = max(0.0, float(np.mean(context_arr)))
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

        context_tensor = torch.tensor(context_arr, dtype=torch.float32)

        pipeline = self._ensure_loaded()
        quantiles, mean = pipeline.predict_quantiles(
            context=context_tensor,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
        )

        q_np = quantiles[0].detach().cpu().numpy()
        mean_np = mean[0].detach().cpu().numpy()

        horizon_dates: List[str] = [
            (start_ts + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(horizon)
        ]
        return QuantileForecast(
            store_nbr=store_nbr,
            family=family,
            horizon_dates=horizon_dates,
            point=mean_np.astype(float).tolist(),
            q10=q_np[:, 0].astype(float).tolist(),
            q50=q_np[:, 1].astype(float).tolist(),
            q90=q_np[:, 2].astype(float).tolist(),
            model_id=self.model_id,
            metadata={
                "repo_id": self.repo_id,
                "context_length": int(len(context_arr)),
                "foundation_model": True,
            },
        ).enforce_monotonicity()
