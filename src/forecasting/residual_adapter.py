"""Covariate residual adapter for foundation-model forecasts (A2.1)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import Forecaster, HORIZON, validate_forecast_frame
from src.forecasting.base import BaseForecaster
from src.forecasting.features import (
    FEATURE_SIGNAL_SOURCE,
    SIGNAL_SOURCES,
    STATIC_COLS,
    build_direct_features,
)


class CovariateResidualAdapter(BaseForecaster):
    """LightGBM residual adapter trained on (y - base_q50) using direct features."""

    name: str = "residual_adapter"

    def __init__(
        self,
        base_forecaster: Forecaster | None = None,
        version: str = "adapter-v1",
        horizon: int = HORIZON,
        dropped_signal_sources: Sequence[str] | None = None,
        **lgbm_kwargs: Any,
    ) -> None:
        self.base_forecaster = base_forecaster
        self.version = version
        self.horizon = horizon
        self.dropped_signal_sources = tuple(dropped_signal_sources or ())
        self.lgbm_params: dict[str, Any] = {
            "objective": "regression_l1",
            "n_estimators": 150,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 50,
            "reg_lambda": 10.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": 1,
            "verbose": -1,
            **lgbm_kwargs,
        }
        self._model: Any = None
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

    def fit(
        self,
        panel: pd.DataFrame,
        train_end: date,
        base_forecasts: pd.DataFrame | None = None,
    ) -> "CovariateResidualAdapter":
        """Fit LightGBM regressor on (sales - base_q50) strictly for date <= train_end."""
        import lightgbm as lgb

        train_end_ts = pd.Timestamp(train_end)
        work = panel.copy()
        work["_date_ts"] = pd.to_datetime(work["date"])
        train_panel = work[work["_date_ts"] <= train_end_ts].copy()
        if train_panel.empty:
            raise ValueError("No training data available at or before train_end.")

        target_col = "sales" if "sales" in train_panel.columns else "unit_sales"

        if base_forecasts is None:
            if self.base_forecaster is None:
                raise ValueError("Either base_forecasts or base_forecaster must be provided.")
            c_date = train_end_ts.date() - timedelta(days=self.horizon)
            base_df = self.base_forecaster.predict(train_panel, cutoff=c_date, horizon=self.horizon)
        else:
            base_df = base_forecasts.copy()

        base_df["_date_ts"] = pd.to_datetime(base_df["date"])
        base_df["_cutoff_date"] = pd.to_datetime(base_df["cutoff"]).dt.date
        base_df = base_df[base_df["_date_ts"] <= train_end_ts].copy()
        if base_df.empty:
            raise ValueError("No base_forecasts rows available at or before train_end.")

        feat_frames: list[pd.DataFrame] = []
        for c_date, grp in base_df.groupby("_cutoff_date", sort=True):
            sids = grp["series_id"].unique().tolist()
            f = build_direct_features(
                train_panel, cutoff=c_date, horizon=self.horizon, series_ids=sids
            )
            f["_date_ts"] = pd.to_datetime(f["date"])
            f["_cutoff_date"] = pd.to_datetime(f["cutoff"]).dt.date
            feat_frames.append(f)

        feats_all = pd.concat(feat_frames, ignore_index=True)
        merged = feats_all.merge(
            base_df[["series_id", "_cutoff_date", "_date_ts", "horizon_step", "q50"]].rename(
                columns={"q50": "base_q50"}
            ),
            on=["series_id", "_cutoff_date", "_date_ts", "horizon_step"],
            how="inner",
        )
        merged = merged.merge(
            train_panel[["series_id", "_date_ts", target_col]].rename(
                columns={target_col: "_y"}
            ),
            on=["series_id", "_date_ts"],
            how="inner",
        )
        if merged.empty:
            raise ValueError("No aligned training rows between features, base_forecasts, and sales.")

        dropped = set(self.dropped_signal_sources)
        excluded_meta = {"series_id", "cutoff", "date", "_date_ts", "_cutoff_date", "_y"}
        feature_sources = {**FEATURE_SIGNAL_SOURCE, "base_q50": "foundation_model"}
        self._feature_cols = [
            col
            for col in merged.columns
            if col not in excluded_meta and feature_sources.get(col) not in dropped
        ]

        X = self._encode_features(merged, fit=True)
        residuals = (merged["_y"] - merged["base_q50"]).to_numpy(dtype=np.float32)

        self._model = lgb.LGBMRegressor(**self.lgbm_params)
        self._model.fit(X, residuals)
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
        base_forecasts: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Predict residual delta and shift base quantiles, clipping at 0 and sorting."""
        if self._model is None:
            raise RuntimeError("CovariateResidualAdapter must be fitted before calling predict().")

        cutoff_date = pd.Timestamp(cutoff).date()
        if base_forecasts is not None:
            base_df = base_forecasts.copy()
            base_df["_cutoff_date"] = pd.to_datetime(base_df["cutoff"]).dt.date
            base_df = base_df[base_df["_cutoff_date"] == cutoff_date].copy()
            if series_ids is not None:
                base_df = base_df[base_df["series_id"].isin(list(series_ids))]
        elif self.base_forecaster is not None:
            base_df = self.base_forecaster.predict(
                panel, cutoff=cutoff_date, horizon=horizon, series_ids=series_ids
            )
        else:
            raise ValueError("Either base_forecasts or base_forecaster must be provided.")

        feats = build_direct_features(
            panel, cutoff=cutoff_date, horizon=horizon, series_ids=series_ids
        )
        feats["_date_ts"] = pd.to_datetime(feats["date"])
        base_df["_date_ts"] = pd.to_datetime(base_df["date"])

        merged = feats.merge(
            base_df[["series_id", "_date_ts", "horizon_step", "q10", "q50", "q90", "mean"]].rename(
                columns={"q50": "base_q50"}
            ),
            on=["series_id", "_date_ts", "horizon_step"],
            how="inner",
        )
        if merged.empty:
            raise ValueError("No aligned rows between direct features and base_forecasts.")

        X = self._encode_features(merged, fit=False)
        delta = self._model.predict(X).astype(np.float32)

        q_mat = np.column_stack(
            [
                merged["q10"].to_numpy(dtype=np.float32) + delta,
                merged["base_q50"].to_numpy(dtype=np.float32) + delta,
                merged["q90"].to_numpy(dtype=np.float32) + delta,
            ]
        )
        q_mat = np.clip(q_mat, 0.0, None)
        q_mat = np.sort(q_mat, axis=1)

        if "mean" in merged.columns and merged["mean"].notna().all():
            mean_col = np.clip(merged["mean"].to_numpy(dtype=np.float32) + delta, 0.0, None)
        else:
            mean_col = q_mat[:, 1]

        out = pd.DataFrame(
            {
                "series_id": merged["series_id"],
                "cutoff": merged["cutoff"],
                "date": merged["date"],
                "horizon_step": merged["horizon_step"].astype(np.int16),
                "model_name": self.name,
                "model_version": self.version,
                "q10": q_mat[:, 0].astype(np.float32),
                "q50": q_mat[:, 1].astype(np.float32),
                "q90": q_mat[:, 2].astype(np.float32),
                "mean": mean_col.astype(np.float32),
            }
        )
        validate_forecast_frame(out)
        return out


def _eval_wql_and_mae(preds: pd.DataFrame, actuals: pd.DataFrame) -> tuple[float, float]:
    merged = preds.merge(actuals, on=["series_id", "date"], how="inner")
    y = merged["sales"].to_numpy(dtype=np.float64)
    q10 = merged["q10"].to_numpy(dtype=np.float64)
    q50 = merged["q50"].to_numpy(dtype=np.float64)
    q90 = merged["q90"].to_numpy(dtype=np.float64)

    mae = float(np.mean(np.abs(y - q50)))
    losses = []
    for alpha, q in ((0.1, q10), (0.5, q50), (0.9, q90)):
        diff = y - q
        pinball = np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)
        losses.append(2.0 * np.mean(pinball))
    denom = max(float(np.mean(np.abs(y))), 1e-6)
    wql = float(np.mean(losses) / denom)
    return wql, mae


def run_adapter_ablation(
    panel: pd.DataFrame,
    base_forecasts: pd.DataFrame,
    cutoffs: Sequence[date],
    output_csv: str | Path | None = None,
    **adapter_kwargs: Any,
) -> pd.DataFrame:
    """Refit adapter with each signal source dropped and report WQL/MAE gain."""
    work = panel.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.date
    actuals = work[["series_id", "date", "sales"]]

    def _eval_source(dropped: Sequence[str]) -> tuple[float, float]:
        all_preds = []
        for c_date in cutoffs:
            adapter = CovariateResidualAdapter(
                dropped_signal_sources=dropped, **adapter_kwargs
            )
            adapter.fit(panel, train_end=c_date, base_forecasts=base_forecasts)
            preds = adapter.predict(panel, cutoff=c_date, base_forecasts=base_forecasts)
            all_preds.append(preds)
        combined = pd.concat(all_preds, ignore_index=True)
        return _eval_wql_and_mae(combined, actuals)

    wql_full, mae_full = _eval_source([])
    rows = []
    for src in SIGNAL_SOURCES:
        wql_drop, mae_drop = _eval_source([src])
        rows.append(
            {
                "signal_source": src,
                "wql_full": wql_full,
                "wql_dropped": wql_drop,
                "wql_gain": wql_drop - wql_full,
                "mae_full": mae_full,
                "mae_dropped": mae_drop,
                "mae_gain": mae_drop - mae_full,
            }
        )

    df = pd.DataFrame(rows)
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df


__all__ = ["CovariateResidualAdapter", "run_adapter_ablation"]
