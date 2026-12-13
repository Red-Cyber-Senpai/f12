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


def compute_paired_ablation_ci(
    baseline_df: pd.DataFrame,
    dropped_df: pd.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    spec: Any | None = None,
) -> dict[str, Any]:
    """Compute paired (cutoff, series_id) block-bootstrap 95% CIs for dropped vs baseline."""
    base_m = compute_metrics(baseline_df, spec=spec)
    drop_m = compute_metrics(dropped_df, spec=spec)

    delta_wql = float(drop_m["wql"] - base_m["wql"])
    delta_mae = float(drop_m["mae"] - base_m["mae"])
    delta_cov = float(drop_m["coverage_80"] - base_m["coverage_80"])
    has_wmae = "wmae" in base_m and "wmae" in drop_m

    b_grp = {k: g for k, g in baseline_df.groupby(["cutoff", "series_id"], sort=True)}
    d_grp = {k: g for k, g in dropped_df.groupby(["cutoff", "series_id"], sort=True)}
    keys = sorted(set(b_grp.keys()) & set(d_grp.keys()))
    if not keys:
        raise ValueError("No paired (cutoff, series_id) blocks between baseline and dropped frames.")

    rng = np.random.default_rng(seed)
    n_blocks = len(keys)
    boot_wql = np.empty(n_boot, dtype=np.float64)
    boot_mae = np.empty(n_boot, dtype=np.float64)
    boot_cov = np.empty(n_boot, dtype=np.float64)
    boot_wmae = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        b_sample = pd.concat([b_grp[keys[i]] for i in idx], ignore_index=True)
        d_sample = pd.concat([d_grp[keys[i]] for i in idx], ignore_index=True)
        bm = compute_metrics(b_sample, spec=spec)
        dm = compute_metrics(d_sample, spec=spec)
        boot_wql[b] = dm["wql"] - bm["wql"]
        boot_mae[b] = dm["mae"] - bm["mae"]
        boot_cov[b] = dm["coverage_80"] - bm["coverage_80"]
        if has_wmae:
            boot_wmae[b] = dm["wmae"] - bm["wmae"]

    wql_lo, wql_hi = np.percentile(boot_wql, [2.5, 97.5])
    mae_lo, mae_hi = np.percentile(boot_mae, [2.5, 97.5])
    cov_lo, cov_hi = np.percentile(boot_cov, [2.5, 97.5])

    out: dict[str, Any] = {
        "baseline_wql": float(base_m["wql"]),
        "dropped_wql": float(drop_m["wql"]),
        "delta_wql": delta_wql,
        "delta_wql_ci_low": float(wql_lo),
        "delta_wql_ci_high": float(wql_hi),
        "delta_mae": delta_mae,
        "delta_mae_ci_low": float(mae_lo),
        "delta_mae_ci_high": float(mae_hi),
        "delta_coverage_80": delta_cov,
        "delta_coverage_80_ci_low": float(cov_lo),
        "delta_coverage_80_ci_high": float(cov_hi),
        "significant": bool(wql_lo > 0.0 or wql_hi < 0.0),
    }
    if has_wmae:
        wmae_lo, wmae_hi = np.percentile(boot_wmae, [2.5, 97.5])
        out["delta_wmae"] = float(drop_m["wmae"] - base_m["wmae"])
        out["delta_wmae_ci_low"] = float(wmae_lo)
        out["delta_wmae_ci_high"] = float(wmae_hi)
    return out


def run_study_ablation(
    study: str,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    dataset_id: str = "favorita",
    spec: Any | None = None,
) -> pd.DataFrame:
    """Aggregate per-cutoff C5 error frames for a study and compute paired bootstrap CIs."""
    del dataset_id
    study_root = storage.data_root() / "experiments" / "ablation" / study
    base_files = sorted((study_root / "none").glob("errors_*.parquet"))
    if not base_files:
        raise FileNotFoundError(f"No baseline errors_*.parquet found under '{study_root / 'none'}'")
    baseline_df = pd.concat([pd.read_parquet(p) for p in base_files], ignore_index=True)

    rows: list[dict[str, Any]] = []
    for sub in sorted(study_root.iterdir()):
        if not sub.is_dir() or sub.name == "none":
            continue
        files = sorted(sub.glob("errors_*.parquet"))
        if not files:
            continue
        dropped_df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        res = compute_paired_ablation_ci(
            baseline_df, dropped_df, n_boot=n_boot, seed=seed, spec=spec
        )
        rows.append({"dropped_source": sub.name, **res})

    return pd.DataFrame(rows)
