"""Walmart weekly backtest runner (A6.8)."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml

from src.contracts.dataset import get_spec
from src.contracts.forecasting import validate_forecast_frame
from src.evaluation.masking import mask_future
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri
from src.forecasting.factory import build_forecaster

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "eval" / "walmart.yaml"


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_wm_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _predict_weekly_seasonal_naive(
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
                t_date = cutoff + timedelta(weeks=step)
                lag52 = t_date - timedelta(weeks=52)
                v = float(s_map.get(lag52, last_val))
                vals.append(max(0.0, v))
        for step, v in enumerate(vals, start=1):
            rows.append(
                {
                    "series_id": sid,
                    "cutoff": cutoff,
                    "date": cutoff + timedelta(weeks=step),
                    "horizon_step": step,
                    "model_name": "seasonal_naive",
                    "model_version": "seasonal_naive-w52",
                    "q10": v,
                    "q50": v,
                    "q90": v,
                    "mean": v,
                }
            )
    df = pd.DataFrame(rows)
    validate_forecast_frame(df)
    return df


def run_walmart_backtest(
    models: Sequence[str] = ("seasonal_naive", "lgbm_quantile", "timesfm", "chronos_bolt"),
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    cutoffs: Sequence[date] | None = None,
    horizon: int | None = None,
    max_series: int | None = None,
    cache_dir: str = "f12://experiments/walmart/forecasts",
    output_csv: str | Path = "experiments/p6_walmart_backtest.csv",
    skip_existing: bool = False,
) -> pd.DataFrame:
    """Run rolling-origin backtests on Walmart weekly panel with dataset-aware metrics."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    spec = get_spec("walmart")
    resolved_horizon = int(horizon or cfg.get("horizon", spec.horizon))
    cutoff_list = (
        sorted(pd.Timestamp(c).date() for c in cutoffs)
        if cutoffs is not None
        else sorted(date.fromisoformat(str(c)) for c in (cfg.get("backtest_cutoffs") or cfg["cutoffs"]))
    )

    panel_path = resolve_uri("f12://processed/panel/walmart/v1/panel.parquet")
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cache_root = resolve_uri(cache_dir)
    raw_panel = panel.drop(columns=["_date"])
    fold_rows: list[dict[str, Any]] = []

    for model_name in models:
        for c_date in cutoff_list:
            pq_path = cache_root / model_name / f"{c_date.isoformat()}.parquet"
            if skip_existing and pq_path.exists():
                forecasts = pd.read_parquet(pq_path)
            else:
                obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
                if model_name == "seasonal_naive":
                    forecasts = _predict_weekly_seasonal_naive(
                        obs_panel, c_date, resolved_horizon, series_ids
                    )
                else:
                    inf_panel = mask_future(raw_panel, cutoff=c_date, horizon=resolved_horizon, spec=spec)
                    forecaster = build_forecaster(model_name)
                    forecaster.fit(obs_panel, train_end=c_date)
                    forecasts = forecaster.predict(
                        inf_panel, cutoff=c_date, horizon=resolved_horizon, series_ids=series_ids
                    )
                validate_forecast_frame(forecasts)
                _atomic_write_parquet(forecasts, pq_path)

            eval_end = c_date + timedelta(weeks=resolved_horizon)
            gt_cols = ["series_id", "_date", "sales"]
            for extra_col in ("is_holiday", "is_holiday_national", "weight"):
                if extra_col in panel.columns:
                    gt_cols.append(extra_col)
            gt = panel[(panel["_date"] > c_date) & (panel["_date"] <= eval_end)][gt_cols].rename(
                columns={"_date": "date", "sales": "y"}
            )

            fc_eval = forecasts.copy()
            fc_eval["date"] = pd.to_datetime(fc_eval["date"]).dt.date
            merged = fc_eval.merge(gt, on=["series_id", "date"], how="inner")

            metrics = compute_metrics(merged, spec=spec) if not merged.empty else {}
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
    parser = argparse.ArgumentParser(description="Run Walmart weekly backtests (A6.8).")
    parser.add_argument(
        "--models",
        default="seasonal_naive,lgbm_quantile,timesfm,chronos_bolt",
        help="Comma-separated model names.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--cache-dir", default="f12://experiments/walmart/forecasts")
    parser.add_argument("--output-csv", default="experiments/p6_walmart_backtest.csv")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    df = run_walmart_backtest(
        models=models,
        config_path=args.config,
        max_series=args.max_series,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        skip_existing=args.skip_existing,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
