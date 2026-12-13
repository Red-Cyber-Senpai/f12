"""Publish C5 truth error frames and generalization gap CSV across 12 cutoffs (A6.1)."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.errors import validate_errors_frame
from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.contracts.panel import BACKTEST_CUTOFFS_EXT
from src.evaluation.errors import score_forecasts
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri
from src.forecasting.ensemble_router import EnsembleRouter
from src.forecasting.features import mask_panel_for_inference

TRUTH_MODELS: tuple[str, ...] = (
    "seasonal_naive",
    "timesfm",
    "chronos_bolt",
    "lgbm_quantile",
    "timesfm+adapter_v2",
    "chronos_bolt+adapter_v2",
    "ensemble_v2",
)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_truth_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _parse_cutoffs(cutoffs_arg: str | None) -> list[date]:
    if cutoffs_arg is None or cutoffs_arg.strip().lower() == "ext":
        return list(BACKTEST_CUTOFFS_EXT)
    return [date.fromisoformat(c.strip()) for c in cutoffs_arg.split(",") if c.strip()]


def _predict_seasonal_naive(
    obs_panel: pd.DataFrame,
    cutoff: date,
    horizon: int,
    series_ids: Sequence[str] | None,
) -> pd.DataFrame:
    work = obs_panel.copy()
    work["_date"] = pd.to_datetime(work["date"]).dt.date
    work = work[work["_date"] <= cutoff].sort_values(["series_id", "_date"])
    t_col = "sales" if "sales" in work.columns else "unit_sales"
    sids = list(series_ids) if series_ids is not None else list(dict.fromkeys(work["series_id"]))

    rows: list[dict[str, Any]] = []
    grouped = {sid: grp for sid, grp in work.groupby("series_id", sort=False)}
    for sid in sids:
        grp = grouped.get(sid)
        if grp is None or grp.empty:
            vals = [0.0] * horizon
        else:
            s_map = grp.set_index("_date")[t_col].to_dict()
            last_val = float(grp[t_col].iloc[-1])
            vals = []
            for step in range(1, horizon + 1):
                t_date = cutoff + timedelta(days=step)
                lag7 = t_date - timedelta(days=7)
                v = float(s_map.get(lag7, last_val))
                vals.append(max(0.0, v))
        for step, v in enumerate(vals, start=1):
            rows.append(
                {
                    "series_id": sid,
                    "cutoff": cutoff,
                    "date": cutoff + timedelta(days=step),
                    "horizon_step": step,
                    "model_name": "seasonal_naive",
                    "model_version": "seasonal_naive-lag7",
                    "q10": v,
                    "q50": v,
                    "q90": v,
                    "mean": v,
                }
            )
    df = pd.DataFrame(rows)
    validate_forecast_frame(df)
    return df


def publish_truth_errors(
    panel_version: str = "v2",
    cutoffs: Sequence[date] | None = None,
    horizon: int = HORIZON,
    max_series: int | None = None,
    output_csv: str | Path = "experiments/p6_generalization_gap.csv",
) -> pd.DataFrame:
    """Publish C5 truth error parquets for 7 models x cutoffs and compute generalization gap CSV."""
    panel_path = resolve_uri(f"f12://processed/panel/{panel_version}/panel.parquet")
    if not panel_path.exists() and panel_version == "v2":
        panel_path = resolve_uri("f12://processed/panel/v1/panel.parquet")
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cutoff_list = sorted(pd.Timestamp(c).date() for c in (cutoffs or BACKTEST_CUTOFFS_EXT))
    p1_root = resolve_uri("f12://experiments/p1_backtest/forecasts")
    p4_root = resolve_uri("f12://experiments/p4_adapter_v2/forecasts")

    def _load_or_fallback(root: Path, subdir: str, c_date: date) -> pd.DataFrame | None:
        pq = root / subdir / f"{c_date.isoformat()}.parquet"
        if not pq.exists():
            return None
        df = pd.read_parquet(pq)
        if series_ids is not None:
            df = df[df["series_id"].isin(series_ids)].copy()
        return df

    forecasts_by_model: dict[str, dict[date, pd.DataFrame]] = {m: {} for m in TRUTH_MODELS}
    for c_date in cutoff_list:
        obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
        forecasts_by_model["seasonal_naive"][c_date] = _predict_seasonal_naive(
            obs_panel, c_date, horizon, series_ids
        )
        for m in ("timesfm", "chronos_bolt", "lgbm_quantile"):
            df = _load_or_fallback(p1_root, m, c_date)
            if df is not None:
                forecasts_by_model[m][c_date] = df
        for m, sub in (("timesfm+adapter_v2", "timesfm_adapter_v2"), ("chronos_bolt+adapter_v2", "chronos_bolt_adapter_v2")):
            df = _load_or_fallback(p4_root, sub, c_date)
            if df is not None:
                forecasts_by_model[m][c_date] = df

    # Build ensemble_v2 causally if component forecasts are available
    ens_comps = [
        c for c in ("timesfm", "chronos_bolt", "lgbm_quantile", "timesfm+adapter_v2", "chronos_bolt+adapter_v2")
        if len(forecasts_by_model[c]) == len(cutoff_list)
    ]
    if ens_comps:
        for idx, c_date in enumerate(cutoff_list):
            if idx == 0:
                forecasts_by_model["ensemble_v2"][c_date] = forecasts_by_model[ens_comps[0]][c_date].copy()
            else:
                obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
                inf_panel = mask_panel_for_inference(panel.drop(columns=["_date"]), cutoff=c_date, horizon=horizon)
                comp_tr = {c: pd.concat([forecasts_by_model[c][tc] for tc in cutoff_list[:idx]], ignore_index=True) for c in ens_comps}
                router = EnsembleRouter(version="ensemble-v2", horizon=horizon)
                router.fit_sparse_weights(comp_tr, obs_panel)
                comp_eval = {c: forecasts_by_model[c][c_date] for c in ens_comps}
                forecasts_by_model["ensemble_v2"][c_date] = router.predict(
                    inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, component_forecasts=comp_eval
                )

    # Publish C5 error parquets and collect per-cutoff WQL
    wql_records: list[dict[str, Any]] = []
    raw_panel = panel.drop(columns=["_date"])
    for m_name, cmap in forecasts_by_model.items():
        for c_date, fc in cmap.items():
            validate_forecast_frame(fc)
            err_df, summary = score_forecasts(fc, raw_panel)
            if "dataset_id" in err_df.columns:
                err_df["dataset_id"] = "favorita"
            validate_errors_frame(err_df)

            out_pq = resolve_uri(
                f"f12://experiments/truth/{m_name}/errors_{c_date.isoformat()}.parquet"
            )
            _atomic_write_parquet(err_df, out_pq)

            wql_val = float(summary.get("wql", compute_metrics(err_df)["wql"]))
            wql_records.append({"model": m_name, "cutoff": c_date, "wql": wql_val})

    # Compute generalization gap (earlier half vs later half of cutoffs)
    wql_df = pd.DataFrame(wql_records)
    mid = max(1, len(cutoff_list) // 2)
    early_set = set(cutoff_list[:mid])
    late_set = set(cutoff_list[mid:]) or early_set

    gap_rows: list[dict[str, Any]] = []
    for m_name in TRUTH_MODELS:
        sub = wql_df[wql_df["model"] == m_name]
        if sub.empty:
            continue
        fit_wql = float(sub[sub["cutoff"].isin(early_set)]["wql"].mean())
        oos_wql = float(sub[sub["cutoff"].isin(late_set)]["wql"].mean())
        rel_gap = (oos_wql - fit_wql) / max(fit_wql, 1e-9)
        gap_rows.append(
            {
                "model": m_name,
                "fit_wql": round(fit_wql, 6),
                "oos_wql": round(oos_wql, 6),
                "relative_gap": round(rel_gap, 6),
                "n_cutoffs": int(len(sub)),
            }
        )

    gap_df = pd.DataFrame(gap_rows)
    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    gap_df.to_csv(out_csv, index=False)
    return gap_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish C5 truth error frames and generalization gap CSV.")
    parser.add_argument("--panel-version", default="v2")
    parser.add_argument("--cutoffs", default="ext")
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--output-csv", default="experiments/p6_generalization_gap.csv")
    args = parser.parse_args()

    df = publish_truth_errors(
        panel_version=args.panel_version,
        cutoffs=_parse_cutoffs(args.cutoffs),
        max_series=args.max_series,
        output_csv=args.output_csv,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
