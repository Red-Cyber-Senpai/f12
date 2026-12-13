"""Phase 2 experiment runner: Residual Adapter + Ensemble Router + Conformal Calibration (A2.1/A2.3/A2.4)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.contracts.forecasting import HORIZON, validate_forecast_frame
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri
from src.forecasting.conformal_calibrator import ConformalCalibrator
from src.forecasting.ensemble_router import EnsembleRouter
from src.forecasting.features import mask_panel_for_inference
from src.forecasting.residual_adapter import CovariateResidualAdapter, run_adapter_ablation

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
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_p2_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _score_fold(forecasts: pd.DataFrame, panel: pd.DataFrame, cutoff: date, horizon: int) -> dict[str, float]:
    eval_end = cutoff + timedelta(days=horizon)
    gt = panel[(panel["_date"] > cutoff) & (panel["_date"] <= eval_end)][
        ["series_id", "_date", "sales"]
    ].rename(columns={"_date": "date", "sales": "y"})

    fc = forecasts.copy()
    fc["date"] = pd.to_datetime(fc["date"]).dt.date
    merged = fc.merge(gt, on=["series_id", "date"], how="inner")
    if merged.empty:
        return {}
    return compute_metrics(merged)


def run_p2_experiments(
    panel_version: str = "v1",
    cache_dir: str = "f12://experiments/p1_backtest/forecasts",
    cutoffs: Sequence[date] | None = None,
    output_dir: str | Path = "experiments",
    horizon: int = HORIZON,
    max_series: int | None = None,
    skip_ablation: bool = False,
) -> pd.DataFrame:
    """Run Phase 2 rolling-origin experiments using cached Phase 1 C3 forecasts."""
    panel_path = _resolve_panel_path(panel_version)
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cutoff_list = sorted(pd.Timestamp(c).date() for c in (cutoffs or DEFAULT_CUTOFFS))
    if len(cutoff_list) < 2:
        raise ValueError("At least 2 cutoffs are required for rolling Phase 2 evaluation.")

    p1_root = resolve_uri(cache_dir)
    p2_cache_root = resolve_uri("f12://experiments/p2_backtest/forecasts")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load cached Phase 1 C3 forecasts
    cached: dict[str, dict[date, pd.DataFrame]] = {
        m: {} for m in ("timesfm", "chronos_bolt", "lgbm_quantile")
    }
    from src.forecasting.postprocess import apply_closed_days

    raw_no_tmp = panel.drop(columns=["_date"])
    for m_name in cached:
        for c_date in cutoff_list:
            pq = p1_root / m_name / f"{c_date.isoformat()}.parquet"
            df = pd.read_parquet(pq)
            if series_ids is not None:
                df = df[df["series_id"].isin(series_ids)].copy()
            cached[m_name][c_date] = apply_closed_days(df, raw_no_tmp)

    fold_rows: list[dict[str, Any]] = []
    oos_ensemble_history: list[pd.DataFrame] = []

    final_router: EnsembleRouter | None = None
    final_calibrator: ConformalCalibrator | None = None

    for idx in range(1, len(cutoff_list)):
        c_date = cutoff_list[idx]
        train_cutoffs = cutoff_list[:idx]
        obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
        inf_panel = mask_panel_for_inference(
            panel.drop(columns=["_date"]), cutoff=c_date, horizon=horizon
        )

        # 1. Raw Phase 1 baselines on this fold
        for base_name in ("timesfm", "chronos_bolt", "lgbm_quantile"):
            m = _score_fold(cached[base_name][c_date], panel, c_date, horizon)
            fold_rows.append({"model": base_name, "cutoff": c_date.isoformat(), "row_type": "fold", **m})

        # 2. CovariateResidualAdapter for timesfm and chronos_bolt
        adapted_preds: dict[str, pd.DataFrame] = {}
        for fm_name in ("timesfm", "chronos_bolt"):
            base_train_df = pd.concat([cached[fm_name][tc] for tc in train_cutoffs], ignore_index=True)
            adapter = CovariateResidualAdapter(version=f"{fm_name}-adapter-v1", horizon=horizon)
            adapter.fit(obs_panel, train_end=c_date, base_forecasts=base_train_df)
            adap_fc = adapter.predict(
                inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, base_forecasts=cached[fm_name][c_date]
            )
            validate_forecast_frame(adap_fc)
            adapted_preds[fm_name] = adap_fc
            _atomic_write_parquet(adap_fc, p2_cache_root / f"{fm_name}_adapted" / f"{c_date.isoformat()}.parquet")

            m = _score_fold(adap_fc, panel, c_date, horizon)
            fold_rows.append({"model": f"{fm_name}+adapter", "cutoff": c_date.isoformat(), "row_type": "fold", **m})

        # 3. EnsembleRouter combining adapted FMs + LGBM
        comp_train = {
            "timesfm": pd.concat([cached["timesfm"][tc] for tc in train_cutoffs], ignore_index=True),
            "chronos_bolt": pd.concat([cached["chronos_bolt"][tc] for tc in train_cutoffs], ignore_index=True),
            "lgbm_quantile": pd.concat([cached["lgbm_quantile"][tc] for tc in train_cutoffs], ignore_index=True),
        }
        router = EnsembleRouter(version="ensemble-v1", horizon=horizon)
        router.fit(obs_panel, train_end=c_date, component_forecasts=comp_train)

        comp_eval = {
            "timesfm": cached["timesfm"][c_date],
            "chronos_bolt": cached["chronos_bolt"][c_date],
            "timesfm+adapter": adapted_preds["timesfm"],
            "chronos_bolt+adapter": adapted_preds["chronos_bolt"],
            "lgbm_quantile": cached["lgbm_quantile"][c_date],
        }
        ens_fc = router.predict(
            inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, component_forecasts=comp_eval
        )
        validate_forecast_frame(ens_fc)
        _atomic_write_parquet(ens_fc, p2_cache_root / "ensemble" / f"{c_date.isoformat()}.parquet")
        final_router = router

        m_ens = _score_fold(ens_fc, panel, c_date, horizon)
        fold_rows.append({"model": "ensemble", "cutoff": c_date.isoformat(), "row_type": "fold", **m_ens})

        # 4. ConformalCalibrator fit on prior OOS ensemble forecasts
        if oos_ensemble_history:
            cal_train = pd.concat(oos_ensemble_history, ignore_index=True)
            calibrator = ConformalCalibrator().fit(cal_train, obs_panel, target_coverage=0.80)
            cal_fc = calibrator.calibrate(ens_fc, panel=obs_panel)
            final_calibrator = calibrator
        else:
            cal_fc = ens_fc.copy()

        validate_forecast_frame(cal_fc)
        _atomic_write_parquet(cal_fc, p2_cache_root / "ensemble_calibrated" / f"{c_date.isoformat()}.parquet")
        m_cal = _score_fold(cal_fc, panel, c_date, horizon)
        fold_rows.append({"model": "ensemble+conformal", "cutoff": c_date.isoformat(), "row_type": "fold", **m_cal})

        oos_ensemble_history.append(ens_fc)

    summary_df = pd.DataFrame(fold_rows)
    if not summary_df.empty:
        metric_cols = [c for c in summary_df.columns if c not in ("model", "cutoff", "row_type")]
        mean_df = (
            summary_df.groupby("model", as_index=False)[metric_cols]
            .mean()
            .assign(cutoff="MEAN", row_type="overall")
        )
        summary_df = pd.concat([summary_df, mean_df], ignore_index=True)

    summary_df.to_csv(out_dir / "p2_backtest.csv", index=False)

    if not skip_ablation:
        timesfm_all = pd.concat([cached["timesfm"][c] for c in cutoff_list], ignore_index=True)
        run_adapter_ablation(
            panel.drop(columns=["_date"]),
            timesfm_all,
            cutoffs=cutoff_list[1:],
            output_csv=out_dir / "p2_adapter_ablation.csv",
        )

    # Save final ensemble + conformal artifacts
    ens_dir = resolve_uri("f12://models/ensemble/ensemble-v1")
    ens_dir.mkdir(parents=True, exist_ok=True)
    if final_router is not None:
        final_router.save(str(ens_dir))
    if final_calibrator is not None:
        final_calibrator.save(str(ens_dir))
    (ens_dir / "p2_summary.json").write_text(
        json.dumps({"cutoffs": [c.isoformat() for c in cutoff_list]}, indent=2) + "\n",
        encoding="utf-8",
    )

    return summary_df


def _resolve_panel_path(panel_version: str) -> Path:
    p = resolve_uri(f"f12://processed/panel/{panel_version}/panel.parquet")
    if not p.exists():
        alt = resolve_uri(f"f12://processed/panel/favorita/{panel_version}/panel.parquet")
        if alt.exists():
            return alt
    return p


def _parse_cutoffs(cutoffs_arg: str | None) -> list[date] | None:
    if cutoffs_arg is None:
        return None
    if cutoffs_arg.strip().lower() == "ext":
        from src.contracts.panel import BACKTEST_CUTOFFS_EXT

        return list(BACKTEST_CUTOFFS_EXT)
    return [date.fromisoformat(c.strip()) for c in cutoffs_arg.split(",") if c.strip()]


def run_p2_adapter_v2(
    panel_version: str = "v1",
    cache_dir: str = "f12://experiments/p1_backtest/forecasts",
    cutoffs: Sequence[date] | None = None,
    output_dir: str | Path = "experiments",
    horizon: int = HORIZON,
    max_series: int | None = None,
) -> pd.DataFrame:
    """Run strictly causal nested walk-forward evaluation for CovariateResidualAdapter(mode='v2')."""
    panel_path = _resolve_panel_path(panel_version)
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cutoff_list = sorted(pd.Timestamp(c).date() for c in (cutoffs or DEFAULT_CUTOFFS))
    p1_root = resolve_uri(cache_dir)
    p4_cache_root = resolve_uri("f12://experiments/p4_adapter_v2/forecasts")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[date, pd.DataFrame]] = {m: {} for m in ("timesfm", "chronos_bolt")}
    from src.forecasting.postprocess import apply_closed_days

    raw_no_tmp = panel.drop(columns=["_date"])
    for m_name in cached:
        for c_date in cutoff_list:
            pq = p1_root / m_name / f"{c_date.isoformat()}.parquet"
            df = pd.read_parquet(pq)
            if series_ids is not None:
                df = df[df["series_id"].isin(series_ids)].copy()
            cached[m_name][c_date] = apply_closed_days(df, raw_no_tmp)

    fold_rows: list[dict[str, Any]] = []
    oos_adap_hist: dict[str, list[pd.DataFrame]] = {"timesfm": [], "chronos_bolt": []}

    for idx, c_date in enumerate(cutoff_list):
        obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
        inf_panel = mask_panel_for_inference(panel.drop(columns=["_date"]), cutoff=c_date, horizon=horizon)

        for fm_name in ("timesfm", "chronos_bolt"):
            raw_fc = cached[fm_name][c_date]
            m_raw = _score_fold(raw_fc, panel, c_date, horizon)
            fold_rows.append({"model": fm_name, "cutoff": c_date.isoformat(), "row_type": "fold", **m_raw})

            if idx == 0:
                adap_fc = raw_fc.copy()
            elif idx == 1:
                c0 = cutoff_list[0]
                c0_fc = cached[fm_name][c0]
                adapter = CovariateResidualAdapter(version=f"{fm_name}-adapter-v2", horizon=horizon, mode="v2")
                adapter.fit(obs_panel, train_end=c_date, base_forecasts=c0_fc)
                c0_dates = sorted(pd.to_datetime(c0_fc["date"]).dt.date.unique())
                val_dates = set(c0_dates[len(c0_dates) // 2 :])
                val_c0 = c0_fc[pd.to_datetime(c0_fc["date"]).dt.date.isin(val_dates)]
                adapter.tune_family_gammas(obs_panel, val_c0)
                adap_fc = adapter.predict(inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, base_forecasts=raw_fc)
            else:
                train_sub = pd.concat([cached[fm_name][tc] for tc in cutoff_list[: idx - 1]], ignore_index=True)
                val_multi = pd.concat([cached[fm_name][tc] for tc in cutoff_list[1:idx]], ignore_index=True)
                tuner = CovariateResidualAdapter(version=f"{fm_name}-adapter-v2", horizon=horizon, mode="v2")
                tuner.fit(obs_panel, train_end=cutoff_list[idx - 1], base_forecasts=train_sub)
                gammas = tuner.tune_family_gammas(obs_panel, val_multi)

                full_train = pd.concat([cached[fm_name][tc] for tc in cutoff_list[:idx]], ignore_index=True)
                adapter = CovariateResidualAdapter(version=f"{fm_name}-adapter-v2", horizon=horizon, mode="v2")
                adapter.fit(obs_panel, train_end=c_date, base_forecasts=full_train)
                adapter.gamma_by_family_ = gammas
                adapter.default_gamma_ = 0.0
                adap_fc = adapter.predict(inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, base_forecasts=raw_fc)

            validate_forecast_frame(adap_fc)
            _atomic_write_parquet(adap_fc, p4_cache_root / f"{fm_name}_adapter_v2" / f"{c_date.isoformat()}.parquet")
            m_adap = _score_fold(adap_fc, panel, c_date, horizon)
            fold_rows.append({"model": f"{fm_name}+adapter_v2", "cutoff": c_date.isoformat(), "row_type": "fold", **m_adap})

            if oos_adap_hist[fm_name]:
                cal = ConformalCalibrator().fit(pd.concat(oos_adap_hist[fm_name], ignore_index=True), obs_panel, target_coverage=0.80)
                cal_fc = cal.calibrate(adap_fc, panel=obs_panel)
            else:
                cal_fc = adap_fc.copy()
            validate_forecast_frame(cal_fc)
            m_cal = _score_fold(cal_fc, panel, c_date, horizon)
            fold_rows.append({"model": f"{fm_name}+adapter_v2+conformal", "cutoff": c_date.isoformat(), "row_type": "fold", **m_cal})
            oos_adap_hist[fm_name].append(adap_fc)

    summary_df = pd.DataFrame(fold_rows)
    if not summary_df.empty:
        metric_cols = [c for c in summary_df.columns if c not in ("model", "cutoff", "row_type")]
        mean_df = (
            summary_df.groupby("model", as_index=False)[metric_cols]
            .mean()
            .assign(cutoff="MEAN", row_type="overall")
        )
        summary_df = pd.concat([summary_df, mean_df], ignore_index=True)

    summary_df.to_csv(out_dir / "p4_adapter_v2.csv", index=False)
    return summary_df


def run_p4_ensemble_v2(
    panel_version: str = "v1",
    cache_dir: str = "f12://experiments/p1_backtest/forecasts",
    cutoffs: Sequence[date] | None = None,
    output_dir: str | Path = "experiments",
    horizon: int = HORIZON,
    max_series: int | None = None,
) -> pd.DataFrame:
    """Run causal nested walk-forward evaluation for Sparse EnsembleRouter v2."""
    panel_path = _resolve_panel_path(panel_version)
    panel = pd.read_parquet(panel_path)
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    series_ids: list[str] | None = None
    if max_series is not None:
        series_ids = sorted(panel["series_id"].unique().tolist())[:max_series]
        panel = panel[panel["series_id"].isin(series_ids)].copy()

    cutoff_list = sorted(pd.Timestamp(c).date() for c in (cutoffs or DEFAULT_CUTOFFS))
    p1_root = resolve_uri(cache_dir)
    p4_adap_root = resolve_uri("f12://experiments/p4_adapter_v2/forecasts")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_sources = {
        "timesfm": p1_root / "timesfm",
        "chronos_bolt": p1_root / "chronos_bolt",
        "lgbm_quantile": p1_root / "lgbm_quantile",
        "timesfm+adapter_v2": p4_adap_root / "timesfm_adapter_v2",
        "chronos_bolt+adapter_v2": p4_adap_root / "chronos_bolt_adapter_v2",
    }
    cached: dict[str, dict[date, pd.DataFrame]] = {k: {} for k in comp_sources}
    for cname, cdir in comp_sources.items():
        for c_date in cutoff_list:
            pq = cdir / f"{c_date.isoformat()}.parquet"
            if pq.exists():
                df = pd.read_parquet(pq)
                if series_ids is not None:
                    df = df[df["series_id"].isin(series_ids)].copy()
                cached[cname][c_date] = df

    active_comps = [c for c, cmap in cached.items() if len(cmap) == len(cutoff_list)]
    fold_rows: list[dict[str, Any]] = []
    oos_ens_hist: list[pd.DataFrame] = []

    for idx in range(1, len(cutoff_list)):
        c_date = cutoff_list[idx]
        obs_panel = panel[panel["_date"] <= c_date].drop(columns=["_date"])
        inf_panel = mask_panel_for_inference(panel.drop(columns=["_date"]), cutoff=c_date, horizon=horizon)

        for cname in active_comps:
            m_c = _score_fold(cached[cname][c_date], panel, c_date, horizon)
            fold_rows.append({"model": cname, "cutoff": c_date.isoformat(), "row_type": "fold", **m_c})

        comp_tr = {
            c: pd.concat([cached[c][tc] for tc in cutoff_list[:idx]], ignore_index=True)
            for c in active_comps
        }
        router = EnsembleRouter(version="ensemble-v2", horizon=horizon)
        if idx >= 2:
            comp_tr_sub = {
                c: pd.concat([cached[c][tc] for tc in cutoff_list[: idx - 1]], ignore_index=True)
                for c in active_comps
            }
            comp_val = {c: cached[c][cutoff_list[idx - 1]] for c in active_comps}
            router.fit_sparse_weights(comp_tr_sub, obs_panel, val_component_forecasts=comp_val, val_actuals_panel=obs_panel)
        else:
            router.fit_sparse_weights(comp_tr, obs_panel)

        comp_eval = {c: cached[c][c_date] for c in active_comps}
        ens_fc = router.predict(inf_panel, cutoff=c_date, horizon=horizon, series_ids=series_ids, component_forecasts=comp_eval)
        validate_forecast_frame(ens_fc)
        fold_rows.append({"model": "ensemble_v2", "cutoff": c_date.isoformat(), "row_type": "fold", **_score_fold(ens_fc, panel, c_date, horizon)})

        if oos_ens_hist:
            cal = ConformalCalibrator().fit(pd.concat(oos_ens_hist, ignore_index=True), obs_panel, target_coverage=0.80)
            cal_fc = cal.calibrate(ens_fc, panel=obs_panel)
        else:
            cal_fc = ens_fc.copy()
        validate_forecast_frame(cal_fc)
        fold_rows.append({"model": "ensemble_v2+conformal", "cutoff": c_date.isoformat(), "row_type": "fold", **_score_fold(cal_fc, panel, c_date, horizon)})
        oos_ens_hist.append(ens_fc)

    summary_df = pd.DataFrame(fold_rows)
    if not summary_df.empty:
        metric_cols = [c for c in summary_df.columns if c not in ("model", "cutoff", "row_type")]
        mean_df = summary_df.groupby("model", as_index=False)[metric_cols].mean().assign(cutoff="MEAN", row_type="overall")
        summary_df = pd.concat([summary_df, mean_df], ignore_index=True)

    summary_df.to_csv(out_dir / "p4_ensemble_v2.csv", index=False)
    return summary_df


def compare_panel_v1_v2(
    cache_dir: str = "f12://experiments/p1_backtest/forecasts",
    cutoffs: Sequence[date] | None = None,
    output_dir: str | Path = "experiments",
    horizon: int = HORIZON,
    max_series: int | None = None,
) -> pd.DataFrame:
    """Compare Sparse EnsembleRouter v2 + Adapter v2 on panel/v1 vs panel/v2."""
    df_v1 = run_p4_ensemble_v2(
        panel_version="v1",
        cache_dir=cache_dir,
        cutoffs=cutoffs,
        output_dir=output_dir,
        horizon=horizon,
        max_series=max_series,
    )
    df_v1 = df_v1[df_v1["row_type"] == "overall"].assign(panel_version="v1")

    df_v2 = run_p4_ensemble_v2(
        panel_version="v2",
        cache_dir=cache_dir,
        cutoffs=cutoffs,
        output_dir=output_dir,
        horizon=horizon,
        max_series=max_series,
    )
    df_v2 = df_v2[df_v2["row_type"] == "overall"].assign(panel_version="v2")

    comp = pd.concat([df_v1, df_v2], ignore_index=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out_dir / "p5_panel_v1_vs_v2.csv", index=False)
    return comp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 experiments on cached P1 forecasts.")
    parser.add_argument("--panel-version", default="v1", help="Panel version.")
    parser.add_argument("--cache-dir", default="f12://experiments/p1_backtest/forecasts", help="P1 cache dir.")
    parser.add_argument("--cutoffs", default=None, help="Comma-separated YYYY-MM-DD cutoffs or 'ext'.")
    parser.add_argument("--output-dir", default="experiments", help="Output directory for CSVs.")
    parser.add_argument("--max-series", type=int, default=None, help="Optional series cap.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip adapter signal ablation.")
    parser.add_argument("--adapter", choices=["v1", "v2"], default="v1", help="Adapter version.")
    parser.add_argument("--adapter-only", action="store_true", help="Run adapter v2 evaluation only.")
    parser.add_argument("--ensemble-v2", action="store_true", help="Run sparse EnsembleRouter v2 evaluation.")
    parser.add_argument("--compare-panel-v1-v2", action="store_true", help="Compare panel/v1 vs panel/v2.")
    args = parser.parse_args()

    cutoffs = _parse_cutoffs(args.cutoffs)
    if args.compare_panel_v1_v2:
        df = compare_panel_v1_v2(
            cache_dir=args.cache_dir,
            cutoffs=cutoffs,
            output_dir=args.output_dir,
            max_series=args.max_series,
        )
    elif args.ensemble_v2:
        df = run_p4_ensemble_v2(
            panel_version=args.panel_version,
            cache_dir=args.cache_dir,
            cutoffs=cutoffs,
            output_dir=args.output_dir,
            max_series=args.max_series,
        )
    elif args.adapter == "v2":
        df = run_p2_adapter_v2(
            panel_version=args.panel_version,
            cache_dir=args.cache_dir,
            cutoffs=cutoffs,
            output_dir=args.output_dir,
            max_series=args.max_series,
        )
    else:
        df = run_p2_experiments(
            panel_version=args.panel_version,
            cache_dir=args.cache_dir,
            cutoffs=cutoffs,
            output_dir=args.output_dir,
            max_series=args.max_series,
            skip_ablation=args.skip_ablation,
        )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
