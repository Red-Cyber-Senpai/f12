"""TimesFM 2.5 zero-shot forecaster (C2/C3)."""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.forecasting.base import BaseForecaster

logger = logging.getLogger(__name__)


class TimesFMForecaster(BaseForecaster):
    """Wrapper around Google TimesFM 2.5 (200M PyTorch) for zero-shot forecasting."""

    name: str = "timesfm"

    def __init__(
        self,
        repo_id: str = "google/timesfm-2.5-200m-pytorch",
        version: str = "timesfm-2.5-200m-zs",
        context_length: int = 512,
        horizon: int = HORIZON,
        batch_size: int = 64,
        device: str = "auto",
    ) -> None:
        self.repo_id = repo_id
        self.version = version
        self.context_length = context_length
        self.horizon = horizon
        self.batch_size = batch_size
        self.device = device
        self._model: Any = None
        self._active_device: str | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_model"] = None
        state["_active_device"] = None
        return state

    def _compile_model(self, model: Any, target_device: str) -> Any:
        import timesfm

        if hasattr(model, "to"):
            model.to(target_device)
        model.compile(
            timesfm.ForecastConfig(
                max_context=self.context_length,
                max_horizon=self.horizon,
                per_core_batch_size=self.batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        return model

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

        import timesfm
        import torch

        token_arg = os.environ.get("HF_TOKEN") or False
        torch.set_float32_matmul_precision("high")
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            self.repo_id, token=token_arg
        )

        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        preferred = (
            "mps" if (self.device == "auto" and mps_available) else (self.device if self.device != "auto" else "cpu")
        )

        try:
            self._model = self._compile_model(model, preferred)
            self._active_device = preferred
            logger.info("TimesFMForecaster loaded on device=%s", preferred)
        except Exception as exc:
            if preferred != "cpu":
                logger.warning(
                    "TimesFMForecaster failed on device=%s (%s); falling back to cpu",
                    preferred,
                    exc,
                )
                self._model = self._compile_model(model, "cpu")
                self._active_device = "cpu"
                logger.info("TimesFMForecaster loaded on device=cpu")
            else:
                raise
        return self._model

    def fit(self, panel: pd.DataFrame, train_end: date) -> "TimesFMForecaster":
        """No-op for zero-shot forecaster."""
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Generate C3 quantile forecasts using only rows with date <= cutoff."""
        if horizon < 1 or horizon > self.horizon:
            raise ValueError(f"horizon must be within [1, {self.horizon}], got {horizon}")

        cutoff_ts = pd.Timestamp(cutoff)
        cutoff_date = cutoff_ts.date()
        panel_dates = pd.to_datetime(panel["date"])
        history = panel[panel_dates <= cutoff_ts].copy()

        if series_ids is not None:
            target_ids = list(series_ids)
            history = history[history["series_id"].isin(target_ids)]
        else:
            target_ids = list(dict.fromkeys(history["series_id"].tolist()))

        if not target_ids:
            raise ValueError("No series available for prediction at or before cutoff.")

        target_col = "sales" if "sales" in history.columns else "unit_sales"
        history = history.sort_values(["series_id", "date"])

        grouped = {
            sid: grp[target_col].tail(self.context_length).to_numpy(dtype=np.float32)
            for sid, grp in history.groupby("series_id", sort=False)
        }

        inputs: list[np.ndarray] = []
        for sid in target_ids:
            arr = grouped.get(sid)
            if arr is None or len(arr) == 0:
                arr = np.zeros(1, dtype=np.float32)
            else:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            inputs.append(arr)

        model = self._ensure_loaded()
        target_dates = [cutoff_date + timedelta(days=step) for step in range(1, horizon + 1)]

        rows: list[dict[str, Any]] = []
        for start in range(0, len(inputs), self.batch_size):
            batch_inputs = inputs[start : start + self.batch_size]
            batch_ids = target_ids[start : start + self.batch_size]

            try:
                point_forecast, quantile_forecast = model.forecast(
                    horizon=horizon,
                    inputs=batch_inputs,
                )
            except Exception as exc:
                if self._active_device != "cpu":
                    logger.warning(
                        "TimesFM forecast failed on device=%s (%s); falling back to cpu",
                        self._active_device,
                        exc,
                    )
                    self._model = self._compile_model(self._model, "cpu")
                    self._active_device = "cpu"
                    point_forecast, quantile_forecast = self._model.forecast(
                        horizon=horizon,
                        inputs=batch_inputs,
                    )
                else:
                    raise

            mean_np = np.clip(np.asarray(point_forecast, dtype=np.float32), 0.0, None)
            q_all = np.asarray(quantile_forecast, dtype=np.float32)
            # quantile_forecast[..., 1/5/9] correspond to q10/q50/q90
            q_sel = np.stack([q_all[..., 1], q_all[..., 5], q_all[..., 9]], axis=-1)
            q_sel = np.clip(q_sel, 0.0, None)
            q_sel = np.sort(q_sel, axis=-1)

            for idx, sid in enumerate(batch_ids):
                for step_idx in range(horizon):
                    rows.append(
                        {
                            "series_id": sid,
                            "cutoff": cutoff_date,
                            "date": target_dates[step_idx],
                            "horizon_step": step_idx + 1,
                            "model_name": self.name,
                            "model_version": self.version,
                            "q10": float(q_sel[idx, step_idx, 0]),
                            "q50": float(q_sel[idx, step_idx, 1]),
                            "q90": float(q_sel[idx, step_idx, 2]),
                            "mean": float(mean_np[idx, step_idx]),
                        }
                    )

        df = pd.DataFrame(rows)
        validate_forecast_frame(df)
        return df


__all__ = ["TimesFMForecaster"]
