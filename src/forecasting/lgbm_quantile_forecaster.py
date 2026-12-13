"""LightGBM direct multi-horizon quantile forecaster (C2/C3)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.forecasting.base import BaseForecaster
from src.forecasting.postprocess import apply_closed_days
from src.forecasting.features import (
    FEATURE_SIGNAL_SOURCE,
    STATIC_COLS,
    build_direct_features,
)

DEFAULT_QUANTILES: tuple[float, float, float] = (0.1, 0.5, 0.9)


class LGBMQuantileForecaster(BaseForecaster):
    """Direct multi-horizon LightGBM quantile forecaster (q10/q50/q90)."""

    name: str = "lgbm_quantile"

    def __init__(
        self,
        version: str = "lgbm-quantile-v1",
        horizon: int = HORIZON,
        quantiles: tuple[float, float, float] = DEFAULT_QUANTILES,
        dropped_signal_sources: Sequence[str] | None = None,
        cutoff_stride: int = 7,
        max_train_cutoffs: int = 8,
        **lgbm_kwargs: Any,
    ) -> None:
        self.version = version
        self.horizon = horizon
        self.quantiles = quantiles
        self.dropped_signal_sources = tuple(dropped_signal_sources or ())
        self.cutoff_stride = cutoff_stride
        self.max_train_cutoffs = max_train_cutoffs
        self.lgbm_params: dict[str, Any] = {
            "n_estimators": 150,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": 1,
            "verbose": -1,
            **lgbm_kwargs,
        }
        self._models: dict[float, Any] = {}
        self._feature_cols: list[str] = []
        self._cat_categories: dict[str, list[Any]] = {}

    def _encode_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        X = df[self._feature_cols].copy()
        for col in self._feature_cols:
            if col in STATIC_COLS:
                if fit:
                    cats = pd.Index(X[col].dropna().unique()).tolist()
                    self._cat_categories[col] = cats
                cats = self._cat_categories.get(col, [])
                X[col] = pd.Categorical(X[col], categories=cats)
            else:
                X[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)
        return X

    def fit(self, panel: pd.DataFrame, train_end: date) -> "LGBMQuantileForecaster":
        """Train one LightGBM quantile regressor per quantile using only date <= train_end."""
        import lightgbm as lgb

        train_end_ts = pd.Timestamp(train_end)
        train_end_date = train_end_ts.date()

        work = panel.copy()
        work["_date_ts"] = pd.to_datetime(work["date"])
        train_panel = work[work["_date_ts"] <= train_end_ts].copy()
        if train_panel.empty:
            raise ValueError("No training data available at or before train_end.")

        target_col = "sales" if "sales" in train_panel.columns else "unit_sales"
        min_date = train_panel["_date_ts"].min().date()

        # Infer step_days (7 for weekly W-FRI, 1 for daily)
        step_days = 1
        u_dates = np.sort(train_panel["_date_ts"].unique())
        if len(u_dates) >= 2:
            diffs = np.diff(u_dates).astype("timedelta64[D]").astype(int)
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0 and int(np.median(pos_diffs)) >= 5:
                step_days = 7

        # Choose direct training cutoffs so cutoff + horizon <= train_end
        latest_cutoff = train_end_date - timedelta(days=step_days)
        earliest_cutoff = min(
            latest_cutoff,
            min_date + timedelta(days=min(28 * step_days, max(step_days, (latest_cutoff - min_date).days // 2))),
        )

        stride_days = self.cutoff_stride if step_days == 1 else max(7, (self.cutoff_stride // 7) * 7)
        cutoffs: list[date] = []
        cur = latest_cutoff
        while cur >= earliest_cutoff and len(cutoffs) < self.max_train_cutoffs:
            cutoffs.append(cur)
            cur -= timedelta(days=stride_days)
        cutoffs.reverse()

        if not cutoffs:
            cutoffs = [latest_cutoff]

        target_lookup = train_panel[["series_id", "_date_ts", target_col]].rename(
            columns={target_col: "_y"}
        )

        frames: list[pd.DataFrame] = []
        for c_date in cutoffs:
            feats = build_direct_features(train_panel, cutoff=c_date, horizon=self.horizon)
            feats["_date_ts"] = pd.to_datetime(feats["date"])
            feats = feats[feats["_date_ts"] <= train_end_ts]
            merged = feats.merge(target_lookup, on=["series_id", "_date_ts"], how="inner")
            if not merged.empty:
                frames.append(merged)

        if not frames:
            raise ValueError("No supervised training rows could be constructed before train_end.")

        train_df = pd.concat(frames, ignore_index=True)
        dropped = set(self.dropped_signal_sources)
        excluded_meta = {"series_id", "cutoff", "date", "_date_ts", "_y"}
        self._feature_cols = [
            col
            for col in train_df.columns
            if col not in excluded_meta
            and FEATURE_SIGNAL_SOURCE.get(col) not in dropped
        ]

        X = self._encode_features(train_df, fit=True)
        y = np.clip(train_df["_y"].to_numpy(dtype=np.float32), 0.0, None)

        self._models = {}
        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                **self.lgbm_params,
            )
            model.fit(X, y)
            self._models[q] = model

        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Generate C3 quantile forecasts using only rows with date <= cutoff."""
        if not self._models:
            raise RuntimeError("LGBMQuantileForecaster must be fitted before calling predict().")

        feats = build_direct_features(
            panel, cutoff=cutoff, horizon=horizon, series_ids=series_ids
        )
        X = self._encode_features(feats, fit=False)

        preds = np.column_stack(
            [self._models[q].predict(X) for q in self.quantiles]
        )
        preds = np.clip(preds, 0.0, None)
        preds = np.sort(preds, axis=1)

        out = pd.DataFrame(
            {
                "series_id": feats["series_id"],
                "cutoff": feats["cutoff"],
                "date": feats["date"],
                "horizon_step": feats["horizon_step"].astype(np.int16),
                "model_name": self.name,
                "model_version": self.version,
                "q10": preds[:, 0].astype(np.float32),
                "q50": preds[:, 1].astype(np.float32),
                "q90": preds[:, 2].astype(np.float32),
                "mean": preds[:, 1].astype(np.float32),
            }
        )
        out = apply_closed_days(out, panel)
        validate_forecast_frame(out)
        return out


__all__ = ["LGBMQuantileForecaster"]
