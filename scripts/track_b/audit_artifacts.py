#!/usr/bin/env python3
"""Phase 0 (B7.0b) artifact & contract readiness audit.

Checks every (dataset x page x artifact_key) against the active storage backend
(live F12_DATA_ROOT or offline fixtures when F12_OFFLINE=1) and writes
reports/v4_artifact_matrix.csv.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.common import storage

OUTPUT_PATH = Path("reports/v4_artifact_matrix.csv")

COLUMNS = [
    "dataset",
    "page",
    "artifact_key",
    "uri",
    "exists",
    "valid_contract",
    "route",
    "status",
    "reason",
]

REQUIRED_ERROR_COLS = {
    "series_id",
    "cutoff",
    "date",
    "q10",
    "q50",
    "q90",
    "y",
    "ae",
    "abs_y",
    "pinball_mean",
    "smape_term",
    "covered_80",
    "weight",
}


def _dataset_prefix(dataset: str) -> str:
    return "" if dataset == "favorita" else f"{dataset}/"


def _check_json(storage: Any, uri: str, required_keys: set[str] | None = None) -> tuple[bool, bool, str]:
    if not storage.exists(uri):
        return False, False, "no_artifact"
    try:
        data = storage.read_json(uri)
    except Exception as exc:
        return True, False, f"invalid_json:{type(exc).__name__}"
    if required_keys and not required_keys.issubset(set(data.keys())):
        missing = sorted(required_keys - set(data.keys()))
        return True, False, f"missing_keys:{','.join(missing)}"
    return True, True, "ok"


def _check_parquet(storage: Any, uri: str, required_cols: set[str] | None = None) -> tuple[bool, bool, str]:
    if not storage.exists(uri):
        return False, False, "no_artifact"
    try:
        df = pd.read_parquet(storage.resolve(uri))
    except Exception as exc:
        return True, False, f"invalid_parquet:{type(exc).__name__}"
    if required_cols:
        missing = sorted(required_cols - set(df.columns))
        if missing:
            return True, False, f"missing_columns:{','.join(missing)}"
    return True, True, "ok"


def _resolve_latest_uri(storage: Any, prefix: str, base_dir: str) -> str | None:
    try:
        files = sorted(storage.list(f"f12://{base_dir}/{prefix}"))
    except Exception:
        return None
    parquets = [f for f in files if f.endswith(".parquet") and "/" not in f.removeprefix(f"f12://{base_dir}/{prefix}")]
    if not parquets:
        parquets = [f for f in files if f.endswith(".parquet")]
    return parquets[-1] if parquets else None


def audit_dataset(storage: Any, dataset: str) -> list[dict[str, Any]]:
    prefix = _dataset_prefix(dataset)
    rows: list[dict[str, Any]] = []

    def add(page: str, key: str, uri: str, exists: bool, valid: bool, route: str, reason: str) -> None:
        status = "ok" if (exists and valid) else "unavailable"
        rows.append(
            {
                "dataset": dataset,
                "page": page,
                "artifact_key": key,
                "uri": uri,
                "exists": str(exists).lower(),
                "valid_contract": str(valid).lower(),
                "route": route,
                "status": status,
                "reason": reason,
            }
        )

    # 1. ForecastExplorer: predictions LATEST + forecasts.parquet
    latest_uri = f"f12://predictions/{prefix}LATEST.json"
    ex, val, rsn = _check_json(storage, latest_uri, {"run_id"})
    add("ForecastExplorer", "predictions_latest", latest_uri, ex, val, "/api/v1/forecast/{series_id}", rsn)

    run_id = None
    if ex and val:
        run_id = storage.read_json(latest_uri).get("run_id")
    fc_uri = f"f12://predictions/{prefix}{run_id}/forecasts.parquet" if run_id else f"f12://predictions/{prefix}<run_id>/forecasts.parquet"
    if run_id:
        ex_fc, val_fc, rsn_fc = _check_parquet(storage, fc_uri, {"series_id", "date", "q10", "q50", "q90"})
    else:
        ex_fc, val_fc, rsn_fc = False, False, "no_artifact"
    add("ForecastExplorer", "forecasts_parquet", fc_uri, ex_fc, val_fc, "/api/v1/forecast/{series_id}", rsn_fc)

    # 2. Inventory: uses predictions + panel
    add("Inventory", "forecasts_parquet", fc_uri, ex_fc, val_fc, "/api/v1/inventory/policy/{series_id}", rsn_fc)

    # 3. Explainability: global.json + local.parquet
    exp_global_uri = f"f12://explanations/{prefix}{run_id}/global.json" if run_id else f"f12://explanations/{prefix}<run_id>/global.json"
    if run_id:
        ex_eg, val_eg, rsn_eg = _check_json(storage, exp_global_uri)
    else:
        ex_eg, val_eg, rsn_eg = False, False, "no_artifact"
    add("Explainability", "explain_global", exp_global_uri, ex_eg, val_eg, "/api/v1/explain/global", rsn_eg)

    exp_local_uri = f"f12://explanations/{prefix}{run_id}/local.parquet" if run_id else f"f12://explanations/{prefix}<run_id>/local.parquet"
    if run_id:
        ex_el, val_el, rsn_el = _check_parquet(storage, exp_local_uri)
    else:
        ex_el, val_el, rsn_el = False, False, "no_artifact"
    add("Explainability", "explain_local", exp_local_uri, ex_el, val_el, "/api/v1/explain/local/{series_id}", rsn_el)

    # 4. Monitoring: C5 errors parquet + pipeline manifest
    err_uri = _resolve_latest_uri(storage, prefix, "monitoring/errors") or f"f12://monitoring/errors/{prefix}<as_of>.parquet"
    if "<as_of>" not in err_uri:
        ex_er, val_er, rsn_er = _check_parquet(storage, err_uri, REQUIRED_ERROR_COLS)
    else:
        ex_er, val_er, rsn_er = False, False, "no_artifact"
    add("Monitoring", "c5_errors_parquet", err_uri, ex_er, val_er, "/api/v1/monitoring/errors/by-tier", rsn_er)

    manifest_uri = f"f12://monitoring/pipeline/{prefix}last_run.json"
    ex_mf, val_mf, rsn_mf = _check_json(storage, manifest_uri)
    add("Monitoring", "pipeline_manifest", manifest_uri, ex_mf, val_mf, "/api/v1/monitoring/pipeline", rsn_mf)

    # 5. Models: registry/model_registry.json filtered by dataset_id
    reg_uri = "f12://registry/model_registry.json"
    ex_rg, val_rg, rsn_rg = _check_json(storage, reg_uri, {"models"})
    if ex_rg and val_rg:
        reg = storage.read_json(reg_uri)
        ds_models = [m for m in reg.get("models", []) if m.get("dataset_id", "favorita") == dataset]
        if not ds_models:
            val_rg = False
            rsn_rg = "empty_for_dataset"
    add("Models", "model_registry", reg_uri, ex_rg, val_rg, "/api/v1/models", rsn_rg)

    # 6. Signals: ablation CSV
    ablation_uri = (
        "f12://experiments/ablation/signal_ablation_walmart.csv"
        if dataset == "walmart"
        else "f12://experiments/ablation/signal_ablation_v2.csv"
    )
    ex_ab = storage.exists(ablation_uri)
    add("Signals", "signal_ablation", ablation_uri, ex_ab, ex_ab, "/api/v1/signals/ablation", "ok" if ex_ab else "no_artifact")

    return rows


def main() -> None:
    all_rows: list[dict[str, Any]] = []
    for ds in ("favorita", "walmart"):
        all_rows.extend(audit_dataset(storage, ds))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    mode = "offline" if os.getenv("F12_OFFLINE") == "1" or not os.getenv("F12_DATA_ROOT") else "live"
    ok_count = sum(1 for r in all_rows if r["status"] == "ok")
    print(f"Wrote {len(all_rows)} rows to {OUTPUT_PATH} (mode={mode}, ok={ok_count}/{len(all_rows)})")


if __name__ == "__main__":
    main()
