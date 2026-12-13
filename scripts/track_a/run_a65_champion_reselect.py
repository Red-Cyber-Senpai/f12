"""Task A6.5: Re-select Favorita champion on panel/v3 and optionally publish holdout."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.errors import validate_errors_frame
from src.contracts.forecasting import (
    HORIZON,
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.contracts.panel import BACKTEST_CUTOFFS_EXT
from src.contracts.registry import ModelRecord
from src.evaluation.errors import score_forecasts
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri
from src.forecasting.conformal_calibrator import ConformalCalibrator
from src.forecasting.ensemble_router import EnsembleRouter
from src.forecasting.postprocess import apply_closed_days
from src.registry.registry import get_model, promote, register

RESELECT_CUTOFFS: tuple[date, ...] = tuple(BACKTEST_CUTOFFS_EXT[1:])  # 11 folds: 2016-09-13..2017-06-20


def _atomic_write_bytes(uri: str, data: bytes) -> None:
    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_a65_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_a65_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _resolve_v3_panel(panel_version: str = "v3") -> Path:
    for rel in (
        f"f12://processed/panel/favorita/{panel_version}/panel.parquet",
        f"f12://processed/panel/{panel_version}/panel.parquet",
    ):
        p = resolve_uri(rel)
        if p.exists():
            return p
    return resolve_uri(f"f12://processed/panel/favorita/{panel_version}/panel.parquet")


def _score_candidate_fold(fc: pd.DataFrame, panel: pd.DataFrame, c_date: date, horizon: int) -> dict[str, float]:
    eval_end = c_date + timedelta(days=horizon)
    gt = panel[(panel["_date"] > c_date) & (panel["_date"] <= eval_end)][
        ["series_id", "_date", "sales"]
    ].rename(columns={"_date": "date", "sales": "y"})
    fc_eval = fc.copy()
    fc_eval["date"] = pd.to_datetime(fc_eval["date"]).dt.date
    merged = fc_eval.merge(gt, on=["series_id", "date"], how="inner")
    if merged.empty:
        return {}
    m = compute_metrics(merged)
    dec_mask = pd.to_datetime(merged["date"]).dt.month == 12
    m["dec_wql"] = compute_metrics(merged[dec_mask])["wql"] if dec_mask.any() else np.nan
    return m


def select_winning_candidate(summary_df: pd.DataFrame) -> str:
    """Select lowest-WQL candidate with coverage_80 in [0.75, 0.85] (fallback to lowest WQL)."""
    overall = summary_df[summary_df["row_type"] == "overall"].copy()
    in_band = overall[(overall["coverage_80"] >= 0.75) & (overall["coverage_80"] <= 0.85)]
    pool = in_band if not in_band.empty else overall
    return str(pool.sort_values("wql", ascending=True).iloc[0]["model"])


def run_a65_champion_reselect(
    panel_version: str = "v3",
    cutoffs: Sequence[date] | None = None,
    horizon: int = HORIZON,
    output_csv: str | Path = "experiments/p6_champion_reselect.csv",
    publish: bool = False,
    holdout_cutoff: date = date(2017, 7, 18),
    run_id: str = "20170718T0000-champion-v3",
    max_series: int | None = None,
) -> tuple[pd.DataFrame, str]:
    """Evaluate v3 candidates across 11 folds, select champion, and optionally publish."""
    panel = pd.read_parquet(_resolve_v3_panel(panel_version))
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date
    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    raw_panel = panel.drop(columns=["_date"])
    cutoff_list = sorted(pd.Timestamp(c).date() for c in (cutoffs or RESELECT_CUTOFFS))

    roots = {
        "timesfm": resolve_uri("f12://experiments/p1_backtest/forecasts/timesfm"),
        "timesfm+adapter": resolve_uri("f12://experiments/p2_backtest/forecasts/timesfm_adapted"),
        "timesfm_cov": resolve_uri("f12://experiments/p6_timesfm_cov/forecasts"),
    }

    fold_rows: list[dict[str, Any]] = []
    oos_adap_hist: list[pd.DataFrame] = []
    ens_hist: list[pd.DataFrame] = []

    for idx, c_date in enumerate(cutoff_list):
        obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
        cand_fcs: dict[str, pd.DataFrame] = {}

        for cname, cdir in roots.items():
            pq = cdir / f"{c_date.isoformat()}.parquet"
            if pq.exists():
                df = pd.read_parquet(pq)
                if series_ids is not None:
                    df = df[df["series_id"].isin(series_ids)].copy()
                cand_fcs[cname] = apply_closed_days(df, raw_panel)

        if "timesfm+adapter" in cand_fcs:
            adap_fc = cand_fcs["timesfm+adapter"]
            if oos_adap_hist:
                cal = ConformalCalibrator().fit(pd.concat(oos_adap_hist, ignore_index=True), obs_panel, target_coverage=0.80)
                cal_fc = apply_closed_days(cal.calibrate(adap_fc, panel=obs_panel), raw_panel)
            else:
                cal_fc = adap_fc.copy()
            cand_fcs["timesfm+adapter+conformal"] = cal_fc
            oos_adap_hist.append(adap_fc)

        if len(cand_fcs) >= 2 and idx >= 1:
            router = EnsembleRouter(version="ensemble-v3", horizon=horizon)
            ens_fc = apply_closed_days(
                router.predict(obs_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, component_forecasts=cand_fcs),
                raw_panel,
            )
            cand_fcs["ensemble_v2"] = ens_fc
            ens_hist.append(ens_fc)

        for cname, fc in cand_fcs.items():
            validate_forecast_frame(fc)
            m = _score_candidate_fold(fc, panel, c_date, horizon)
            fold_rows.append({"model": cname, "cutoff": c_date.isoformat(), "row_type": "fold", **m})

    summary_df = pd.DataFrame(fold_rows)
    if summary_df.empty:
        raise RuntimeError("No candidate forecasts found for champion re-selection.")

    metric_cols = [c for c in summary_df.columns if c not in ("model", "cutoff", "row_type")]
    mean_df = (
        summary_df.groupby("model", as_index=False)[metric_cols]
        .mean()
        .assign(cutoff="MEAN", row_type="overall")
    )
    summary_df = pd.concat([summary_df, mean_df], ignore_index=True)

    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)

    winner = select_winning_candidate(summary_df)

    if publish:
        # Publish winning holdout forecast if available
        holdout_pq = roots.get(winner, roots["timesfm"]) / f"{holdout_cutoff.isoformat()}.parquet"
        if not holdout_pq.exists():
            holdout_pq = roots["timesfm"] / f"{holdout_cutoff.isoformat()}.parquet"
        if holdout_pq.exists():
            h_fc = apply_closed_days(pd.read_parquet(holdout_pq), raw_panel)
            validate_forecast_frame(h_fc)
            fc_uri = f"f12://predictions/{run_id}/forecasts.parquet"
            _atomic_write_parquet(h_fc, resolve_uri(fc_uri))

            err_df, _ = score_forecasts(h_fc, raw_panel)
            validate_errors_frame(err_df)
            _atomic_write_parquet(err_df, resolve_uri(f"f12://experiments/truth/{winner}/errors_{holdout_cutoff.isoformat()}.parquet"))

            now_utc = datetime.now(timezone.utc)
            ptr = LatestPointer(
                run_id=run_id,
                model_version=winner,
                cutoff=holdout_cutoff.isoformat(),
                horizon=horizon,
                created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                forecasts_uri=fc_uri,
                explanations_uri=None,
            )
            validate_latest_pointer(ptr)
            _atomic_write_bytes("f12://predictions/LATEST.json", (json.dumps(ptr.to_dict(), indent=2) + "\n").encode("utf-8"))

            try:
                get_model(winner)
            except KeyError:
                register(
                    ModelRecord(
                        version=winner,
                        model_type=winner,
                        artifact_uri=f"f12://models/{winner}/",
                        panel_version=panel_version,
                        train_end=holdout_cutoff.isoformat(),
                        status="challenger",
                        created_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        notes="A6.5 v3 champion",
                    )
                )
            promote(winner, reason="A6.5 v3 champion re-selection")

    return summary_df, winner


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-select Favorita champion on panel/v3 (A6.5).")
    parser.add_argument("--panel-version", default="v3")
    parser.add_argument("--output-csv", default="experiments/p6_champion_reselect.csv")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--max-series", type=int, default=None)
    args = parser.parse_args()

    df, winner = run_a65_champion_reselect(
        panel_version=args.panel_version,
        output_csv=args.output_csv,
        publish=args.publish,
        max_series=args.max_series,
    )
    print(f"Winning candidate: {winner}")
    print(df[df["row_type"] == "overall"].to_string(index=False))


if __name__ == "__main__":
    main()
