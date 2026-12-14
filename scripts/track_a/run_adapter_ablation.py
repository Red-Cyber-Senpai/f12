"""Publish drop-one-source C5 error frames for Adapter v2 ablation (A5.1)."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.contracts.errors import validate_errors_frame
from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.contracts.panel import BACKTEST_CUTOFFS_EXT, SIGNAL_SOURCES
from src.evaluation.errors import score_forecasts
from src.forecasting.base import resolve_uri
from src.forecasting.features import mask_panel_for_inference
from src.forecasting.residual_adapter import CovariateResidualAdapter


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_abl_", suffix=".parquet")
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


def run_adapter_ablation_publish(
    dataset: str = "favorita",
    panel_version: str | None = None,
    cutoffs: Sequence[date] | None = None,
    study: str = "p5",
    base_model: str = "timesfm",
    cache_dir: str | None = None,
    horizon: int | None = None,
    max_series: int | None = None,
) -> list[Path]:
    """Fit Adapter v2 with each signal source dropped and publish C5 error parquets."""
    from src.contracts.dataset import get_spec

    spec = get_spec(dataset)
    resolved_horizon = int(horizon or spec.horizon)
    if dataset == "walmart":
        panel_uri = "f12://processed/panel/walmart/v1/panel.parquet"
        resolved_cache = cache_dir or "f12://experiments/walmart/forecasts"
        default_cutoffs = list(BACKTEST_CUTOFFS_EXT)
    else:
        pv = panel_version or "v2"
        panel_uri = f"f12://processed/panel/{pv}/panel.parquet"
        resolved_cache = cache_dir or "f12://experiments/p1_backtest/forecasts"
        default_cutoffs = list(BACKTEST_CUTOFFS_EXT)

    panel_path = resolve_uri(panel_uri)
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cutoff_list = sorted(pd.Timestamp(c).date() for c in (cutoffs or default_cutoffs))
    p1_root = resolve_uri(resolved_cache)

    cached_base: dict[date, pd.DataFrame] = {}
    for c_date in cutoff_list:
        pq = p1_root / base_model / f"{c_date.isoformat()}.parquet"
        df = pd.read_parquet(pq)
        if series_ids is not None:
            df = df[df["series_id"].isin(series_ids)].copy()
        cached_base[c_date] = df

    sources_to_run: list[str | None] = [None, *SIGNAL_SOURCES]
    written_paths: list[Path] = []

    for src in sources_to_run:
        src_label = src if src is not None else "none"
        dropped = [src] if src is not None else []

        for idx, c_date in enumerate(cutoff_list):
            obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
            inf_panel = mask_panel_for_inference(
                panel.drop(columns=["_date"]), cutoff=c_date, horizon=resolved_horizon
            )
            raw_fc = cached_base[c_date]

            if idx == 0:
                pred_fc = raw_fc.copy()
            else:
                train_base = pd.concat(
                    [cached_base[tc] for tc in cutoff_list[:idx]], ignore_index=True
                )
                adapter = CovariateResidualAdapter(
                    version=f"{base_model}-abl-{src_label}",
                    horizon=resolved_horizon,
                    dropped_signal_sources=dropped,
                    mode="v2",
                )
                adapter.fit(obs_panel, train_end=c_date, base_forecasts=train_base)
                adapter.default_gamma_ = 1.0
                pred_fc = adapter.predict(
                    inf_panel,
                    cutoff=c_date,
                    horizon=resolved_horizon,
                    series_ids=series_ids,
                    base_forecasts=raw_fc,
                )

            validate_forecast_frame(pred_fc)
            errors_df, _ = score_forecasts(pred_fc, panel.drop(columns=["_date"]))
            validate_errors_frame(errors_df)

            out_path = resolve_uri(
                f"f12://experiments/ablation/{study}/{src_label}/errors_{c_date.isoformat()}.parquet"
            )
            _atomic_write_parquet(errors_df, out_path)
            written_paths.append(out_path)

    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish drop-one-source C5 error frames (A5.1).")
    parser.add_argument("--dataset", default="favorita", choices=["favorita", "walmart"])
    parser.add_argument("--panel-version", default=None, choices=["v1", "v2"])
    parser.add_argument("--cutoffs", default="ext", help="'ext' or comma-separated YYYY-MM-DD.")
    parser.add_argument("--study", default="p5")
    parser.add_argument("--base-model", default="timesfm")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-series", type=int, default=None)
    args = parser.parse_args()

    paths = run_adapter_ablation_publish(
        dataset=args.dataset,
        panel_version=args.panel_version,
        cutoffs=_parse_cutoffs(args.cutoffs),
        study=args.study,
        base_model=args.base_model,
        cache_dir=args.cache_dir,
        max_series=args.max_series,
    )
    print(f"Published {len(paths)} C5 ablation error files.")


if __name__ == "__main__":
    main()
