"""Signal ablation study using LightGBM quantile models (B2.2, zero torch)."""

from __future__ import annotations

import json
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common import storage
from src.contracts import HORIZON, QUANTILES
from src.evaluation.metrics import compute_metrics

ABLATION_VARIANTS: dict[str, list[str]] = {
    "all_signals": [],
    "drop_calendar": [
        "is_holiday_national",
        "is_holiday_regional",
        "is_holiday_local",
        "is_workday",
        "is_payday",
        "event_flag",
    ],
    "drop_promotion": ["onpromotion"],
    "drop_macro_oil": ["oil_price"],
    "drop_store_traffic": ["transactions"],
    "drop_weather": ["temp_max_c", "precip_mm"],
    "drop_search_trends": ["search_index"],
    "internal_only": [
        "oil_price",
        "transactions",
        "temp_max_c",
        "precip_mm",
        "search_index",
    ],
}

_BASE_FEATURE_COLS: tuple[str, ...] = (
    "store_nbr",
    "cluster",
    "onpromotion",
    "is_holiday_national",
    "is_holiday_regional",
    "is_holiday_local",
    "is_workday",
    "is_payday",
    "event_flag",
    "oil_price",
    "transactions",
    "temp_max_c",
    "precip_mm",
    "search_index",
)


def _prepare_features(
    panel: pd.DataFrame,
    masked_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    df = panel.sort_values(["series_id", "date"]).copy()
    dt = pd.to_datetime(df["date"])
    df["dow"] = dt.dt.dayofweek.astype("int8")
    df["dom"] = dt.dt.day.astype("int8")
    df["lag_7"] = df.groupby("series_id")["sales"].shift(7).fillna(0.0).astype("float32")
    df["lag_14"] = df.groupby("series_id")["sales"].shift(14).fillna(0.0).astype("float32")

    for col in masked_cols:
        if col in df.columns:
            df[col] = 0.0

    feat_cols = [c for c in _BASE_FEATURE_COLS if c in df.columns] + ["dow", "dom", "lag_7", "lag_14"]
    for c in feat_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype("float32")
    return df, feat_cols


def run_signal_ablation(
    panel: pd.DataFrame,
    *,
    cutoff: date,
    horizon: int = HORIZON,
    max_series: int | None = None,
) -> pd.DataFrame:
    """Run LightGBM quantile ablation across signal variants and return summary DataFrame."""
    work = panel.copy()
    work["_date"] = pd.to_datetime(work["date"]).dt.date
    if max_series is not None:
        keep_ids = sorted(work["series_id"].unique())[:max_series]
        work = work[work["series_id"].isin(keep_ids)].copy()

    end_date = cutoff + timedelta(days=horizon)
    rows: list[dict[str, Any]] = []

    for variant, masked in ABLATION_VARIANTS.items():
        feat_df, feat_cols = _prepare_features(work, masked)
        train_df = feat_df[feat_df["_date"] <= cutoff]
        val_df = feat_df[(feat_df["_date"] > cutoff) & (feat_df["_date"] <= end_date)]
        if train_df.empty or val_df.empty:
            raise ValueError(f"Insufficient train/val rows around cutoff {cutoff}.")

        X_tr = train_df[feat_cols].to_numpy(dtype=np.float32)
        y_tr = train_df["sales"].to_numpy(dtype=np.float32)
        X_va = val_df[feat_cols].to_numpy(dtype=np.float32)
        y_va = val_df["sales"].to_numpy(dtype=np.float32)

        preds: dict[float, np.ndarray] = {}
        for q in QUANTILES:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=40,
                learning_rate=0.1,
                num_leaves=15,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
            model.fit(X_tr, y_tr)
            preds[q] = np.clip(model.predict(X_va), 0.0, None)

        stacked = np.sort(np.vstack([preds[0.1], preds[0.5], preds[0.9]]), axis=0)
        eval_frame = pd.DataFrame(
            {
                "y": y_va,
                "q10": stacked[0],
                "q50": stacked[1],
                "q90": stacked[2],
            }
        )
        m = compute_metrics(eval_frame)
        rows.append(
            {
                "variant": variant,
                "masked_columns": ",".join(masked) if masked else "none",
                "wql": m["wql"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "coverage_80": m["coverage_80"],
            }
        )

    out = pd.DataFrame(rows)
    base_wql = float(out.loc[out["variant"] == "all_signals", "wql"].iloc[0])
    base_cov = float(out.loc[out["variant"] == "all_signals", "coverage_80"].iloc[0])
    out["delta_wql"] = out["wql"] - base_wql
    out["delta_coverage_80"] = out["coverage_80"] - base_cov
    return out


def publish_ablation_report(
    ablation_df: pd.DataFrame,
    *,
    output_uri: str = "f12://experiments/ablation/signal_ablation.csv",
) -> str:
    """Publish ablation CSV + JSON atomically to storage."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "signal_ablation.csv"
        ablation_df.to_csv(csv_path, index=False)
        storage.publish(csv_path, output_uri)

    json_uri = output_uri.rsplit(".", 1)[0] + ".json"
    storage.write_json(ablation_df.to_dict(orient="records"), json_uri)
    return output_uri
