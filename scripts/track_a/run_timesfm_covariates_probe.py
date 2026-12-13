"""Benchmark TimesFM native covariates vs zero-shot TimesFM and TimesFM+adapter_v2 (A6.4)."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.contracts.panel import BACKTEST_CUTOFFS_EXT
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri
from src.forecasting.factory import build_forecaster
from src.forecasting.features import mask_panel_for_inference


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_tfm_cov_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_timesfm_covariates_probe(
    panel_version: str = "v2",
    cutoffs: Sequence[date] | None = None,
    horizon: int = HORIZON,
    max_series: int | None = None,
    cache_dir: str = "f12://experiments/p6_timesfm_cov/forecasts",
    output_csv: str | Path = "experiments/p6_timesfm_covariates.csv",
    skip_existing: bool = True,
) -> pd.DataFrame:
    """Run timesfm_cov across cutoffs and compare against cached timesfm & timesfm+adapter_v2."""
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
    cov_root = resolve_uri(cache_dir)
    p1_root = resolve_uri("f12://experiments/p1_backtest/forecasts/timesfm")
    p4_root = resolve_uri("f12://experiments/p4_adapter_v2/forecasts/timesfm_adapter_v2")

    forecaster = build_forecaster("timesfm_cov", version="timesfm-2.5-200m-cov")
    fold_rows: list[dict[str, Any]] = []

    for c_date in cutoff_list:
        pq_cov = cov_root / f"{c_date.isoformat()}.parquet"
        if skip_existing and pq_cov.exists():
            cov_fc = pd.read_parquet(pq_cov)
        else:
            inf_panel = mask_panel_for_inference(
                panel.drop(columns=["_date"]), cutoff=c_date, horizon=horizon
            )
            cov_fc = forecaster.predict(
                inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids
            )
            validate_forecast_frame(cov_fc)
            _atomic_write_parquet(cov_fc, pq_cov)

        candidates: dict[str, pd.DataFrame] = {"timesfm_cov": cov_fc}
        for cname, cpath in (
            ("timesfm", p1_root / f"{c_date.isoformat()}.parquet"),
            ("timesfm+adapter_v2", p4_root / f"{c_date.isoformat()}.parquet"),
        ):
            if cpath.exists():
                df_c = pd.read_parquet(cpath)
                if series_ids is not None:
                    df_c = df_c[df_c["series_id"].isin(series_ids)].copy()
                candidates[cname] = df_c

        eval_end = c_date + timedelta(days=horizon)
        gt = panel[(panel["_date"] > c_date) & (panel["_date"] <= eval_end)][
            ["series_id", "_date", "sales"]
        ].rename(columns={"_date": "date", "sales": "y"})

        for m_name, fc in candidates.items():
            fc_eval = fc.copy()
            fc_eval["date"] = pd.to_datetime(fc_eval["date"]).dt.date
            merged = fc_eval.merge(gt, on=["series_id", "date"], how="inner")
            metrics = compute_metrics(merged) if not merged.empty else {}
            fold_rows.append(
                {"model": m_name, "cutoff": c_date.isoformat(), "row_type": "fold", **metrics}
            )

    summary_df = pd.DataFrame(fold_rows)
    if not summary_df.empty:
        metric_cols = [c for c in summary_df.columns if c not in ("model", "cutoff", "row_type")]
        mean_df = (
            summary_df.groupby("model", as_index=False)[metric_cols]
            .mean()
            .assign(cutoff="MEAN", row_type="overall")
        )
        summary_df = pd.concat([summary_df, mean_df], ignore_index=True)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TimesFM native covariates (A6.4).")
    parser.add_argument("--panel-version", default="v2")
    parser.add_argument("--cutoffs", default="ext")
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--cache-dir", default="f12://experiments/p6_timesfm_cov/forecasts")
    parser.add_argument("--output-csv", default="experiments/p6_timesfm_covariates.csv")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    cutoffs = (
        list(BACKTEST_CUTOFFS_EXT)
        if args.cutoffs.strip().lower() == "ext"
        else [date.fromisoformat(c.strip()) for c in args.cutoffs.split(",") if c.strip()]
    )
    df = run_timesfm_covariates_probe(
        panel_version=args.panel_version,
        cutoffs=cutoffs,
        max_series=args.max_series,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        skip_existing=args.skip_existing,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
