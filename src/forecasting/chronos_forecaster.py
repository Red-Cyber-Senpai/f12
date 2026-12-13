"""Chronos-Bolt zero-shot forecaster (C2/C3)."""

from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.forecasting.base import BaseForecaster
from src.forecasting.postprocess import apply_closed_days


class ChronosBoltForecaster(BaseForecaster):
    """Wrapper around Amazon Chronos-Bolt for zero-shot probabilistic forecasting."""

    name: str = "chronos_bolt"

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-small",
        version: str = "chronos-bolt-small-zs",
        context_length: int = 512,
        batch_size: int = 64,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.version = version
        self.context_length = context_length
        self.batch_size = batch_size
        self.device = device
        self._pipeline: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pipeline"] = None
        return state

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _ensure_loaded(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

        import torch
        from chronos import BaseChronosPipeline

        token_arg = os.environ.get("HF_TOKEN") or False
        resolved_device = self._resolve_device()
        self._pipeline = BaseChronosPipeline.from_pretrained(
            self.model_id,
            device_map=resolved_device,
            torch_dtype=torch.float32,
            token=token_arg,
        )
        return self._pipeline

    def fit(self, panel: pd.DataFrame, train_end: date) -> "ChronosBoltForecaster":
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
        if horizon < 1 or horizon > HORIZON:
            raise ValueError(f"horizon must be within [1, {HORIZON}], got {horizon}")

        import torch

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

        contexts: list[Any] = []
        valid_ids: list[str] = []
        for sid in target_ids:
            arr = grouped.get(sid)
            if arr is None or len(arr) == 0:
                arr = np.zeros(1, dtype=np.float32)
            else:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            contexts.append(torch.tensor(arr, dtype=torch.float32))
            valid_ids.append(sid)

        pipeline = self._ensure_loaded()
        step_days = 1
        u_dates = np.sort(panel_dates.unique())
        if len(u_dates) >= 2:
            diffs = np.diff(u_dates).astype("timedelta64[D]").astype(int)
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0 and int(np.median(pos_diffs)) >= 5:
                step_days = 7
        target_dates = [cutoff_date + timedelta(days=step * step_days) for step in range(1, horizon + 1)]

        rows: list[dict[str, Any]] = []
        for start in range(0, len(contexts), self.batch_size):
            batch_ctx = contexts[start : start + self.batch_size]
            batch_ids = valid_ids[start : start + self.batch_size]

            quantiles, mean = pipeline.predict_quantiles(
                context=batch_ctx,
                prediction_length=horizon,
                quantile_levels=[0.1, 0.5, 0.9],
            )
            q_np = np.clip(quantiles.detach().cpu().numpy(), 0.0, None)
            q_np = np.sort(q_np, axis=-1)
            mean_np = (
                np.clip(mean.detach().cpu().numpy(), 0.0, None)
                if mean is not None
                else None
            )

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
                            "q10": float(q_np[idx, step_idx, 0]),
                            "q50": float(q_np[idx, step_idx, 1]),
                            "q90": float(q_np[idx, step_idx, 2]),
                            "mean": (
                                float(mean_np[idx, step_idx])
                                if mean_np is not None
                                else None
                            ),
                        }
                    )

        df = pd.DataFrame(rows)
        df = apply_closed_days(df, panel)
        validate_forecast_frame(df)
        return df


ChronosForecaster = ChronosBoltForecaster

__all__ = ["ChronosBoltForecaster", "ChronosForecaster"]
