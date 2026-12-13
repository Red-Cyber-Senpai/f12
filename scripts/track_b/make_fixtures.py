"""Generate deterministic offline synthetic fixtures under tests/fixtures/ (B0.5)."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import HORIZON
from src.contracts.dataset import get_spec
from src.contracts.panel import SCHEMA_VERSION
from src.contracts.adaptation import (
    AdaptationDecision,
    CovariateDriftEvent,
    DriftReport,
    SeriesDriftEvent,
    validate_adaptation_decision,
    validate_drift_report,
)
from src.contracts.errors import validate_errors_frame
from src.contracts.explain import (
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import (
    LatestPointer,
    validate_forecast_frame,
    validate_latest_pointer,
)
from src.contracts.panel import HOLDOUT_CUTOFF, validate_panel
from src.contracts.pipeline import PipelineManifest, PipelineStage, validate_pipeline_manifest
from src.contracts.registry import ModelRecord, Registry, validate_registry

FIXTURES_ROOT = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
RUN_ID = "20170718T0000-ens"
MODEL_NAME = "ensemble"
MODEL_VERSION = "ens-2017.07.18-01"


def _build_panel(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2015-01-01", "2017-08-15", freq="D")
    n_days = len(dates)
    stores = [(1, "A", "Quito", "Pichincha", 1), (2, "B", "Guayaquil", "Guayas", 2)]
    families = ["GROCERY I", "BEVERAGES", "CLEANING"]
    shift_date = pd.Timestamp("2016-04-16")

    rows: list[dict[str, object]] = []
    for store_nbr, store_type, city, state, cluster in stores:
        for fam_idx, family in enumerate(families):
            series_id = f"{store_nbr}__{family}"
            base = 45.0 + 15.0 * store_nbr + 10.0 * fam_idx
            for d_idx, ts in enumerate(dates):
                dow = ts.dayofweek
                weekly = 12.0 if dow in (4, 5, 6) else 0.0
                promo = int(rng.random() < 0.15)
                shift = 1.4 if ts >= shift_date else 1.0
                is_closed = int(ts.month == 12 and ts.day == 25)
                sales = (
                    0.0
                    if is_closed
                    else max(
                        0.0,
                        (base + weekly + 18.0 * promo) * shift + rng.normal(0.0, 2.5),
                    )
                )
                rows.append(
                    {
                        "series_id": series_id,
                        "date": ts.date(),
                        "store_nbr": np.int16(store_nbr),
                        "family": family,
                        "store_type": store_type,
                        "city": city,
                        "state": state,
                        "cluster": np.int16(cluster),
                        "sales": np.float32(round(sales, 2)),
                        "onpromotion": np.int32(promo),
                        "is_holiday_national": np.int8(is_closed),
                        "is_holiday_regional": np.int8(0),
                        "is_holiday_local": np.int8(0),
                        "is_workday": np.int8(0 if dow >= 5 or is_closed else 1),
                        "is_payday": np.int8(1 if ts.day == 15 or ts.is_month_end else 0),
                        "event_flag": np.int8(1 if ts == shift_date else 0),
                        "oil_price": np.float32(50.0 + 5.0 * np.sin(d_idx / 30.0)),
                        "transactions": np.float32(1000.0 + 100.0 * store_nbr + weekly * 5.0),
                        "temp_max_c": np.float32(21.0 + 2.0 * np.cos(d_idx / 60.0)),
                        "precip_mm": np.float32(max(0.0, rng.normal(1.0, 1.5))),
                        "temp_max_c_fc": np.float32(21.0 + 2.0 * np.cos(d_idx / 60.0)),
                        "precip_mm_fc": np.float32(max(0.0, rng.normal(1.0, 1.5))),
                        "search_index": np.float32(50.0 + 10.0 * promo),
                        "search_trends_missing": np.int8(0),
                        "is_closed": np.int8(is_closed),
                        "is_closed_future": np.int8(is_closed),
                        "days_to_holiday": np.int16(10),
                        "days_since_holiday": np.int16(10),
                        "holiday_window": np.int8(is_closed),
                        "is_dec24": np.int8(ts.month == 12 and ts.day == 24),
                        "is_dec31": np.int8(ts.month == 12 and ts.day == 31),
                    }
                )
    df = pd.DataFrame(rows)
    int16_cols = ["store_nbr", "cluster"]
    int32_cols = ["onpromotion"]
    int8_cols = [
        "is_holiday_national",
        "is_holiday_regional",
        "is_holiday_local",
        "is_workday",
        "is_payday",
        "event_flag",
        "search_trends_missing",
        "is_closed",
        "is_closed_future",
        "holiday_window",
        "is_dec24",
        "is_dec31",
    ]
    for c in ("days_to_holiday", "days_since_holiday"):
        df[c] = df[c].astype("int16")
    float32_cols = [
        "sales",
        "oil_price",
        "transactions",
        "temp_max_c",
        "precip_mm",
        "temp_max_c_fc",
        "precip_mm_fc",
        "search_index",
    ]
    for c in int16_cols:
        df[c] = df[c].astype("int16")
    for c in int32_cols:
        df[c] = df[c].astype("int32")
    for c in int8_cols:
        df[c] = df[c].astype("int8")
    for c in float32_cols:
        df[c] = df[c].astype("float32")
    return df


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. C1 Panel
    panel_dir = FIXTURES_ROOT / "processed" / "panel" / "v1"
    panel_dir.mkdir(parents=True, exist_ok=True)
    panel = _build_panel(rng)
    panel_path = panel_dir / "panel.parquet"
    panel.to_parquet(panel_path, index=False)
    sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    panel_meta = {
        "schema_version": SCHEMA_VERSION,
        "panel_version": "v1",
        "created_at": "2017-08-16T00:00:00Z",
        "date_min": "2015-01-01",
        "date_max": "2017-08-15",
        "n_series": int(panel["series_id"].nunique()),
        "columns": {
            "sales": {"dtype": "float32", "kind": "target", "source": "favorita"},
            "oil_price": {"dtype": "float32", "kind": "past_observed", "source": "macro_oil"},
        },
        "signals": {
            "weather": {"coverage_pct": 100.0, "last_date": "2017-08-15", "lag_days": 0},
            "search_trends": {
                "coverage_pct": 100.0,
                "last_date": "2017-08-15",
                "lag_days": 7,
                "families_covered": 3,
                "families_total": 3,
            },
        },
        "weather_fc_method": "persistence_noise",
        "weather_fc_seed": 42,
        "sha256": sha,
    }
    (panel_dir / "panel_meta.json").write_text(json.dumps(panel_meta, indent=2), encoding="utf-8")
    validate_panel(panel, meta=panel_meta)

    # 2. C4 Registry
    reg_dir = FIXTURES_ROOT / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(
        schema_version=SCHEMA_VERSION,
        champion=MODEL_VERSION,
        models=[
            ModelRecord(
                version=MODEL_VERSION,
                model_type="ensemble",
                components=["lgbm_quantile-2017.07.18-01"],
                artifact_uri=f"f12://models/ensemble/{MODEL_VERSION}/",
                panel_version="v1",
                train_end="2017-06-20",
                parent_version=None,
                status="champion",
                metrics={"wql": 0.11, "mase": 0.72, "coverage_80": 0.82},
                created_at="2017-07-18T00:00:00Z",
                notes="offline fixture champion",
            ),
            ModelRecord(
                version="lgbm_quantile-2017.07.18-01",
                model_type="lgbm_quantile",
                components=[],
                artifact_uri="f12://models/lgbm_quantile/lgbm_quantile-2017.07.18-01/",
                panel_version="v1",
                train_end="2017-06-20",
                parent_version=None,
                status="challenger",
                metrics={"wql": 0.13, "mase": 0.79, "coverage_80": 0.80},
                created_at="2017-07-18T00:00:00Z",
                notes="offline fixture challenger",
            ),
        ],
    )
    validate_registry(registry)
    (reg_dir / "model_registry.json").write_text(
        json.dumps(registry.to_dict(), indent=2), encoding="utf-8"
    )

    # 3. C3 Forecasts & LATEST.json
    pred_dir = FIXTURES_ROOT / "predictions" / RUN_ID
    pred_dir.mkdir(parents=True, exist_ok=True)
    series_ids = sorted(panel["series_id"].unique())
    f_rows: list[dict[str, object]] = []
    for sid in series_ids:
        sub = panel[(panel["series_id"] == sid) & (panel["date"] > HOLDOUT_CUTOFF)].sort_values("date")
        for step_idx, (_, row) in enumerate(sub.iterrows(), start=1):
            q50 = float(max(1.0, row["sales"] * 0.98))
            q10 = float(max(0.0, q50 * 0.85))
            q90 = float(q50 * 1.15)
            f_rows.append(
                {
                    "series_id": sid,
                    "cutoff": HOLDOUT_CUTOFF,
                    "date": row["date"],
                    "horizon_step": np.int16(step_idx),
                    "model_name": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "q10": np.float32(q10),
                    "q50": np.float32(q50),
                    "q90": np.float32(q90),
                    "mean": np.float32(q50),
                    "y": np.float32(row["sales"]),
                }
            )
    f_full = pd.DataFrame(f_rows)
    forecasts = f_full.drop(columns=["y"]).copy()
    validate_forecast_frame(forecasts)
    forecasts.to_parquet(pred_dir / "forecasts.parquet", index=False)

    latest = LatestPointer(
        schema_version=SCHEMA_VERSION,
        run_id=RUN_ID,
        model_version=MODEL_VERSION,
        cutoff=HOLDOUT_CUTOFF.isoformat(),
        horizon=HORIZON,
        created_at="2017-07-18T01:00:00Z",
        forecasts_uri=f"f12://predictions/{RUN_ID}/forecasts.parquet",
        explanations_uri=f"f12://explanations/{RUN_ID}/",
    )
    validate_latest_pointer(latest)
    (FIXTURES_ROOT / "predictions" / "LATEST.json").write_text(
        json.dumps(latest.to_dict(), indent=2), encoding="utf-8"
    )

    # 4. C5 Errors (v2)
    err_dir = FIXTURES_ROOT / "monitoring" / "errors"
    err_dir.mkdir(parents=True, exist_ok=True)
    errors = f_full.copy()
    errors["ae"] = np.abs(errors["y"] - errors["q50"]).astype("float32")
    errors["wql"] = (errors["ae"] / np.maximum(errors["y"], 1.0) * 0.1).astype("float32")
    errors["abs_y"] = np.abs(errors["y"]).astype("float32")
    errors["pinball_mean"] = (errors["ae"] * 0.5).astype("float32")
    errors["smape_term"] = (
        2.0 * errors["ae"] / np.maximum(np.abs(errors["y"]) + np.abs(errors["q50"]), 1e-6)
    ).astype("float32")
    errors["covered_80"] = (errors["y"] >= errors["q10"]) & (errors["y"] <= errors["q90"])
    errors["dataset_id"] = "favorita"
    errors["weight"] = np.float32(1.0)
    validate_errors_frame(errors)
    errors.to_parquet(err_dir / f"{HOLDOUT_CUTOFF.isoformat()}.parquet", index=False)

    # 5. C6 Drift report & AdaptationDecision
    drift_dir = FIXTURES_ROOT / "monitoring" / "drift"
    drift_dir.mkdir(parents=True, exist_ok=True)
    drift_report = DriftReport(
        schema_version=SCHEMA_VERSION,
        as_of="2016-04-24",
        model_version=MODEL_VERSION,
        series_drift=[
            SeriesDriftEvent(
                series_id="1__GROCERY I",
                detector="adwin_wql",
                detected_on="2016-04-19",
                severity=0.42,
            )
        ],
        covariate_drift=[CovariateDriftEvent(column="transactions", psi=0.31)],
        share_series_drifting=0.17,
        trigger=True,
        trigger_reason="share_series_drifting>0.10",
        shock_class="persistent",
        persistence_windows=2,
    )
    validate_drift_report(drift_report)
    (drift_dir / "2016-04-24.json").write_text(
        json.dumps(drift_report.to_dict(), indent=2), encoding="utf-8"
    )

    decision = AdaptationDecision(
        schema_version=SCHEMA_VERSION,
        decision_id="dec-0001",
        as_of="2016-04-24",
        trigger="drift",
        strategy="lgbm_refit",
        incumbent_version=MODEL_VERSION,
        candidate_version="lgbm_quantile-2016.04.24-01",
        incumbent_metrics={"wql": 0.25, "coverage_80": 0.74},
        candidate_metrics={"wql": 0.18, "coverage_80": 0.81},
        gate={"min_wql_gain": 0.02, "coverage_band": [0.72, 0.88], "max_family_regression": 0.10},
        promoted=True,
        reason="wql improved with coverage in band",
        dry_run=False,
        duration_s=12.5,
        tier=2,
        action="adapter_refit",
        rollback_of=None,
        post_promotion_check={"windows": 2, "shadow_wql_delta": -0.03, "rolled_back": False},
    )
    validate_adaptation_decision(decision)
    (reg_dir / "decisions.jsonl").write_text(
        json.dumps(decision.to_dict()) + "\n", encoding="utf-8"
    )

    # D6 Pipeline manifest
    pipe_dir = FIXTURES_ROOT / "monitoring" / "pipeline"
    pipe_dir.mkdir(parents=True, exist_ok=True)
    manifest = PipelineManifest(
        run_id=RUN_ID,
        started_at="2017-07-18T00:00:00Z",
        finished_at="2017-07-18T00:05:00Z",
        ok=True,
        stages=[
            PipelineStage(name="panel_build", status="ok", returncode=0, duration_s=12.0, retries=0),
            PipelineStage(name="batch_forecast", status="ok", returncode=0, duration_s=45.0, retries=0),
        ],
    )
    validate_pipeline_manifest(manifest)
    (pipe_dir / "last_run.json").write_text(
        json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
    )

    # 6. C7 Explanations
    exp_dir = FIXTURES_ROOT / "explanations" / RUN_ID
    exp_dir.mkdir(parents=True, exist_ok=True)
    exp_rows: list[dict[str, object]] = []
    for _, row in forecasts.iterrows():
        q50 = float(row["q50"])
        base_val = np.float32(q50 * 0.7)
        rem = q50 - float(base_val)
        c1 = np.float32(rem * 0.6)
        c2 = np.float32(rem - float(c1))
        exp_rows.append(
            {
                "series_id": row["series_id"],
                "cutoff": row["cutoff"],
                "date": row["date"],
                "horizon_step": np.int16(row["horizon_step"]),
                "model_version": MODEL_VERSION,
                "component": "ensemble",
                "feature": "lag_7",
                "feature_value": np.float32(q50),
                "contribution": c1,
                "signal_source": "lag_history",
                "base_value": base_val,
                "kind": "additive",
            }
        )
        exp_rows.append(
            {
                "series_id": row["series_id"],
                "cutoff": row["cutoff"],
                "date": row["date"],
                "horizon_step": np.int16(row["horizon_step"]),
                "model_version": MODEL_VERSION,
                "component": "ensemble",
                "feature": "onpromotion",
                "feature_value": np.float32(0.0),
                "contribution": c2,
                "signal_source": "promotion",
                "base_value": base_val,
                "kind": "additive",
            }
        )
    for sid in series_ids:
        for wk in range(1, 9):
            exp_rows.append(
                {
                    "series_id": sid,
                    "cutoff": HOLDOUT_CUTOFF,
                    "date": HOLDOUT_CUTOFF + timedelta(days=1),
                    "horizon_step": np.int16(0),
                    "model_version": MODEL_VERSION,
                    "component": "foundation_model",
                    "feature": f"context_week_-{wk}",
                    "feature_value": np.float32(0.0),
                    "contribution": np.float32(0.1 * wk),
                    "signal_source": "foundation_model",
                    "base_value": np.float32(0.0),
                    "kind": "saliency",
                }
            )
    local_exp = pd.DataFrame(exp_rows)
    validate_local_explanations(local_exp, forecasts=forecasts)
    local_exp.to_parquet(exp_dir / "local.parquet", index=False)

    global_exp = {
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "method": "tree_shap+fm_decomposition",
        "by_feature": [
            {"feature": "lag_7", "signal_source": "lag_history", "mean_abs_contribution": 12.4},
            {"feature": "onpromotion", "signal_source": "promotion", "mean_abs_contribution": 8.1},
        ],
        "by_source": [
            {"signal_source": "lag_history", "share": 0.6},
            {"signal_source": "promotion", "share": 0.4},
        ],
        "attribution_space": "unit",
        "saliency_by_context_week": [0.1 * k for k in range(1, 9)],
    }
    validate_global_explanations(global_exp)
    (exp_dir / "global.json").write_text(json.dumps(global_exp, indent=2), encoding="utf-8")

    # 7. Tiny weekly Walmart fixture (D1/D2)
    w_dir = FIXTURES_ROOT / "processed" / "panel" / "walmart" / "v1"
    w_dir.mkdir(parents=True, exist_ok=True)
    w_dates = pd.date_range(end="2012-10-26", periods=70, freq="W-FRI")
    w_rows = []
    for dept in (1, 2, 3):
        sid = f"1__{dept}"
        for idx_w, ts in enumerate(w_dates):
            w_rows.append(
                {
                    "series_id": sid,
                    "date": ts.date(),
                    "store_nbr": np.int16(1),
                    "dept": np.int16(dept),
                    "store_type": "A",
                    "size": np.int32(151315),
                    "sales": np.float32(15000.0 + 500.0 * dept + 100.0 * np.sin(idx_w)),
                    "is_holiday": np.int8(1 if idx_w % 13 == 0 else 0),
                    "markdown1": np.float32(0.0),
                    "markdown2": np.float32(0.0),
                    "markdown3": np.float32(0.0),
                    "markdown4": np.float32(0.0),
                    "markdown5": np.float32(0.0),
                    "temperature": np.float32(65.0),
                    "fuel_price": np.float32(3.5),
                    "cpi": np.float32(211.0),
                    "unemployment": np.float32(7.5),
                    "weight": np.float32(5.0 if idx_w % 13 == 0 else 1.0),
                }
            )
    w_panel = pd.DataFrame(w_rows)
    w_spec = get_spec("walmart")
    w_meta = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "walmart",
        "panel_version": "v1",
        "n_series": 3,
    }
    validate_panel(w_panel, meta=w_meta, spec=w_spec)
    w_panel.to_parquet(w_dir / "panel.parquet", index=False)
    (w_dir / "panel_meta.json").write_text(json.dumps(w_meta, indent=2), encoding="utf-8")

    # Walmart C3 forecasts + LATEST.json
    w_run_id = "20120727T0000-lgbm"
    w_pred_dir = FIXTURES_ROOT / "predictions" / "walmart" / w_run_id
    w_pred_dir.mkdir(parents=True, exist_ok=True)
    w_cutoff = w_spec.holdout_cutoff
    w_fc_rows = []
    for sid in sorted(w_panel["series_id"].unique()):
        sub = w_panel[(w_panel["series_id"] == sid) & (w_panel["date"] > w_cutoff)].sort_values("date")
        for step_idx, (_, r) in enumerate(sub.iterrows(), start=1):
            q50 = float(r["sales"])
            w_fc_rows.append(
                {
                    "series_id": sid,
                    "cutoff": w_cutoff,
                    "date": r["date"],
                    "horizon_step": np.int16(step_idx),
                    "model_name": "lgbm_quantile",
                    "model_version": "wal-lgbm-v1",
                    "q10": np.float32(q50 * 0.9),
                    "q50": np.float32(q50),
                    "q90": np.float32(q50 * 1.1),
                    "mean": np.float32(q50),
                    "y": np.float32(q50),
                    "weight": np.float32(r["weight"]),
                }
            )
    w_full = pd.DataFrame(w_fc_rows)
    w_fc = w_full.drop(columns=["y", "weight"]).copy()
    validate_forecast_frame(w_fc)
    w_fc.to_parquet(w_pred_dir / "forecasts.parquet", index=False)
    w_latest = LatestPointer(
        schema_version=SCHEMA_VERSION,
        run_id=w_run_id,
        model_version="wal-lgbm-v1",
        cutoff=w_cutoff.isoformat(),
        horizon=w_spec.horizon,
        created_at="2012-07-27T01:00:00Z",
        forecasts_uri=f"f12://predictions/walmart/{w_run_id}/forecasts.parquet",
        explanations_uri=f"f12://explanations/walmart/{w_run_id}/",
    )
    validate_latest_pointer(w_latest)
    (FIXTURES_ROOT / "predictions" / "walmart" / "LATEST.json").write_text(
        json.dumps(w_latest.to_dict(), indent=2), encoding="utf-8"
    )

    # Walmart C5 errors
    w_err_dir = FIXTURES_ROOT / "monitoring" / "errors" / "walmart"
    w_err_dir.mkdir(parents=True, exist_ok=True)
    w_err = w_full.drop(columns=["weight"]).copy()
    w_err["ae"] = np.float32(0.0)
    w_err["wql"] = np.float32(0.01)
    w_err["abs_y"] = np.abs(w_err["y"]).astype("float32")
    w_err["pinball_mean"] = np.float32(0.0)
    w_err["smape_term"] = np.float32(0.0)
    w_err["covered_80"] = True
    w_err["dataset_id"] = "walmart"
    w_err["weight"] = w_full["weight"].astype("float32")
    validate_errors_frame(w_err)
    w_err.to_parquet(w_err_dir / f"{w_cutoff.isoformat()}.parquet", index=False)

    # Walmart C7 explanations
    w_exp_dir = FIXTURES_ROOT / "explanations" / "walmart" / w_run_id
    w_exp_dir.mkdir(parents=True, exist_ok=True)
    w_exp_rows = []
    for _, r in w_fc.iterrows():
        q50 = float(r["q50"])
        w_exp_rows.append(
            {
                "series_id": r["series_id"],
                "cutoff": r["cutoff"],
                "date": r["date"],
                "horizon_step": np.int16(r["horizon_step"]),
                "model_version": "wal-lgbm-v1",
                "component": "lgbm",
                "feature": "is_holiday",
                "feature_value": np.float32(0.0),
                "contribution": np.float32(q50 * 0.2),
                "signal_source": "calendar",
                "base_value": np.float32(q50 * 0.8),
                "kind": "additive",
            }
        )
    w_local = pd.DataFrame(w_exp_rows)
    validate_local_explanations(w_local, forecasts=w_fc)
    w_local.to_parquet(w_exp_dir / "local.parquet", index=False)
    w_global = {
        "schema_version": SCHEMA_VERSION,
        "model_version": "wal-lgbm-v1",
        "method": "tree_shap",
        "by_feature": [{"feature": "is_holiday", "signal_source": "calendar", "mean_abs_contribution": 150.0}],
        "by_source": [{"signal_source": "calendar", "share": 1.0}],
        "attribution_space": "unit",
    }
    validate_global_explanations(w_global)
    (w_exp_dir / "global.json").write_text(json.dumps(w_global, indent=2), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in FIXTURES_ROOT.rglob("*") if p.is_file())
    print(f"Generated offline fixtures under {FIXTURES_ROOT} ({total_bytes / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
