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
from src.forecasting.postprocess import apply_closed_days

logger = logging.getLogger(__name__)


DEFAULT_COVARIATE_COLS: tuple[str, ...] = (
    "onpromotion",
    "is_holiday_national",
    "is_holiday_regional",
    "is_holiday_local",
    "is_payday",
    "is_workday",
    "event_flag",
    "is_closed_future",
)
DEFAULT_STATIC_COLS: tuple[str, ...] = ("store_nbr", "family")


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
        use_covariates: bool = False,
        covariate_cols: Sequence[str] | None = None,
        static_cols: Sequence[str] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.version = version
        self.context_length = context_length
        self.horizon = horizon
        self.batch_size = batch_size
        self.device = device
        self.use_covariates = use_covariates
        self.covariate_cols = tuple(covariate_cols) if covariate_cols is not None else DEFAULT_COVARIATE_COLS
        self.static_cols = tuple(static_cols) if static_cols is not None else DEFAULT_STATIC_COLS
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
                return_backcast=self.use_covariates,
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

    def _build_covariates_for_batch(
        self,
        panel: pd.DataFrame,
        batch_ids: Sequence[str],
        cutoff_ts: pd.Timestamp,
        horizon: int,
        ctx_lengths: Sequence[int],
    ) -> tuple[dict[str, list[list[float]]], dict[str, list[Any]]]:
        """Build dynamic numerical covariates (context + horizon) and static categoricals."""
        end_ts = cutoff_ts + pd.Timedelta(days=horizon)
        work = panel.copy()
        work["series_id"] = work["series_id"].astype(str)
        work["_date_ts"] = pd.to_datetime(work["date"])
        batch_id_strs = [str(s) for s in batch_ids]
        work = work[(work["_date_ts"] <= end_ts) & (work["series_id"].isin(batch_id_strs))].sort_values(
            ["series_id", "_date_ts"]
        )

        present_dyn = [c for c in self.covariate_cols if c in work.columns]
        present_stat = [c for c in self.static_cols if c in work.columns]

        dyn_covs: dict[str, list[list[float]]] = {c: [] for c in present_dyn}
        stat_covs: dict[str, list[Any]] = {c: [] for c in present_stat}

        grouped = {str(sid): grp for sid, grp in work.groupby("series_id", sort=False, observed=True)}
        for sid, ctx_len in zip(batch_id_strs, ctx_lengths):
            grp = grouped.get(sid)
            if grp is None or grp.empty:
                for c in present_dyn:
                    dyn_covs[c].append([0.0] * (ctx_len + horizon))
                for c in present_stat:
                    stat_covs[c].append(0)
                continue

            hist_part = grp[grp["_date_ts"] <= cutoff_ts].tail(ctx_len)
            fut_part = grp[grp["_date_ts"] > cutoff_ts].head(horizon)
            for c in present_dyn:
                h_vals = np.nan_to_num(hist_part[c].to_numpy(dtype=np.float64), nan=0.0).tolist()
                f_vals = np.nan_to_num(fut_part[c].to_numpy(dtype=np.float64), nan=0.0).tolist()
                if len(h_vals) < ctx_len:
                    h_vals = [0.0] * (ctx_len - len(h_vals)) + h_vals
                if len(f_vals) < horizon:
                    f_vals = f_vals + [0.0] * (horizon - len(f_vals))
                dyn_covs[c].append([float(v) for v in (h_vals + f_vals)])

            last_row = hist_part.iloc[-1] if not hist_part.empty else grp.iloc[0]
            for c in present_stat:
                val = last_row[c]
                if isinstance(val, (int, np.integer)):
                    stat_covs[c].append(int(val))
                else:
                    # Integer-encode string categoricals deterministically
                    stat_covs[c].append(abs(hash(str(val))) % 100000)

        return dyn_covs, stat_covs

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
        step_days = 1
        u_dates = np.sort(panel_dates.unique())
        if len(u_dates) >= 2:
            diffs = np.diff(u_dates).astype("timedelta64[D]").astype(int)
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0 and int(np.median(pos_diffs)) >= 5:
                step_days = 7
        target_dates = [cutoff_date + timedelta(days=step * step_days) for step in range(1, horizon + 1)]

        rows: list[dict[str, Any]] = []
        for start in range(0, len(inputs), self.batch_size):
            batch_inputs = inputs[start : start + self.batch_size]
            batch_ids = target_ids[start : start + self.batch_size]

            try:
                point_forecast, quantile_forecast = model.forecast(
                    horizon=horizon,
                    inputs=list(batch_inputs),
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
                        inputs=list(batch_inputs),
                    )
                else:
                    raise

            n_real = len(batch_ids)
            mean_np = np.clip(np.asarray(point_forecast, dtype=np.float32)[:n_real], 0.0, None)
            q_all = np.asarray(quantile_forecast, dtype=np.float32)[:n_real]
            # quantile_forecast[..., 1/5/9] correspond to q10/q50/q90
            q_sel = np.stack([q_all[..., 1], q_all[..., 5], q_all[..., 9]], axis=-1)

            if self.use_covariates:
                batch_ctx_lens = [len(arr) for arr in batch_inputs]
                dyn_covs, stat_covs = self._build_covariates_for_batch(
                    panel, batch_ids, cutoff_ts, horizon, batch_ctx_lens
                )
                if dyn_covs or stat_covs:
                    for k, vals in dyn_covs.items():
                        if len(vals) != len(batch_inputs):
                            raise ValueError(
                                f"Covariate '{k}' batch length {len(vals)} != {len(batch_inputs)}"
                            )
                        for idx_s, seq in enumerate(vals):
                            expected_len = len(batch_inputs[idx_s]) + horizon
                            if len(seq) != expected_len:
                                raise ValueError(
                                    f"Covariate '{k}'[{idx_s}] length {len(seq)} != {expected_len}"
                                )
                    cov_res = model.forecast_with_covariates(
                        inputs=[arr.tolist() for arr in batch_inputs],
                        dynamic_numerical_covariates=dyn_covs or None,
                        static_categorical_covariates=stat_covs or None,
                        ridge=1.0,
                        force_on_cpu=True,
                    )
                    xreg_raw = cov_res[0] if isinstance(cov_res, tuple) else cov_res
                    xreg_np = np.clip(np.asarray(xreg_raw, dtype=np.float32)[:, :horizon], 0.0, None)
                    raw_tail = mean_np[:, -horizon:]
                    q_sel = q_sel[:, -horizon:, :]
                    delta = xreg_np - raw_tail
                    q_sel = q_sel + delta[..., None]
                    mean_np = xreg_np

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
        df = apply_closed_days(df, panel)
        validate_forecast_frame(df)
        return df


__all__ = ["TimesFMForecaster"]
