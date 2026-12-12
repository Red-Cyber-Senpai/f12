"""Phase 1 rolling-origin backtest runner (A1.6)."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri
from src.forecasting.factory import build_forecaster
from src.forecasting.features import mask_panel_for_inference

DEFAULT_CUTOFFS: tuple[date, ...] = (
    date(2017, 1, 31),
    date(2017, 2, 28),
    date(2017, 3, 28),
    date(2017, 4, 25),
    date(2017, 5, 23),
    date(2017, 6, 20),
)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_bt_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_p1_backtest(
    models: Sequence[str] = ("lgbm_quantile", "chronos_bolt", "timesfm"),
    panel_version: str = "v1",
    cutoffs: Sequence[date] | None = None,
    horizon: int = HORIZON,
    max_series: int | None = None,
    cache_dir: str = "f12://experiments/p1_backtest/forecasts",
    output_csv: str | Path = "experiments/p1_backtest.csv",
    skip_existing: bool = False,
) -> pd.DataFrame:
    """Run rolling-origin backtests across models and cutoffs, caching C3 parquets."""
    panel_path = resolve_uri(f"f12://processed/panel/{panel_version}/panel.parquet")
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cutoff_list = list(cutoffs) if cutoffs is not None else list(DEFAULT_CUTOFFS)
    cache_root = resolve_uri(cache_dir)

    fold_rows: list[dict[str, Any]] = []
    for model_name in models:
        for c_date in cutoff_list:
            pq_path = cache_root / model_name / f"{c_date.isoformat()}.parquet"
            if skip_existing and pq_path.exists():
                forecasts = pd.read_parquet(pq_path)
            else:
                obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
                inf_panel = mask_panel_for_inference(
                    panel.drop(columns=["_date"]), cutoff=c_date, horizon=horizon
                )
                forecaster = build_forecaster(model_name)
                forecaster.fit(obs_panel, train_end=c_date)
                forecasts = forecaster.predict(
                    inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids
                )
                validate_forecast_frame(forecasts)
                _atomic_write_parquet(forecasts, pq_path)

            eval_end = c_date + timedelta(days=horizon)
            gt = panel[(panel["_date"] > c_date) & (panel["_date"] <= eval_end)][
                ["series_id", "_date", "sales"]
            ].rename(columns={"_date": "date", "sales": "y"})

            fc_eval = forecasts.copy()
            fc_eval["date"] = pd.to_datetime(fc_eval["date"]).dt.date
            merged = fc_eval.merge(gt, on=["series_id", "date"], how="inner")

            metrics = compute_metrics(merged) if not merged.empty else {}
            fold_rows.append(
                {
                    "model": model_name,
                    "cutoff": c_date.isoformat(),
                    "row_type": "fold",
                    **metrics,
                }
            )

    summary_df = pd.DataFrame(fold_rows)
    if not summary_df.empty:
        metric_cols = [
            c for c in summary_df.columns if c not in ("model", "cutoff", "row_type")
        ]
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


def _parse_cutoffs(cutoffs_arg: str | None) -> list[date] | None:
    if cutoffs_arg is None:
        return None
    if cutoffs_arg.strip().lower() == "ext":
        from src.contracts.panel import BACKTEST_CUTOFFS_EXT

        return list(BACKTEST_CUTOFFS_EXT)
    return [date.fromisoformat(c.strip()) for c in cutoffs_arg.split(",") if c.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 rolling-origin backtests.")
    parser.add_argument(
        "--models",
        default="lgbm_quantile,chronos_bolt,timesfm",
        help="Comma-separated model names.",
    )
    parser.add_argument("--panel-version", default="v1", help="Panel version.")
    parser.add_argument(
        "--cutoffs",
        default=None,
        help="Comma-separated YYYY-MM-DD cutoffs (defaults to PLAN.md P1 cutoffs).",
    )
    parser.add_argument("--horizon", type=int, default=HORIZON, help="Forecast horizon.")
    parser.add_argument("--max-series", type=int, default=None, help="Cap number of series.")
    parser.add_argument(
        "--cache-dir",
        default="f12://experiments/p1_backtest/forecasts",
        help="Cache directory URI for C3 forecast parquets.",
    )
    parser.add_argument(
        "--output-csv",
        default="experiments/p1_backtest.csv",
        help="Output summary CSV path.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse cached C3 forecast parquets if present.",
    )
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cutoffs = _parse_cutoffs(args.cutoffs)
    df = run_p1_backtest(
        models=models,
        panel_version=args.panel_version,
        cutoffs=cutoffs,
        horizon=args.horizon,
        max_series=args.max_series,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        skip_existing=args.skip_existing,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
