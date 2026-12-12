"""Batch explanation publishing CLI (A3.3 / C7)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, datetime, timezone
from typing import Any, Sequence

import pandas as pd

from src.contracts.explain import (
    validate_global_explanations,
    validate_local_explanations,
)
from src.contracts.forecasting import LatestPointer, validate_latest_pointer
from src.explainability.explainability_engine import explain_batch
from src.forecasting.base import resolve_uri
from src.forecasting.factory import load_forecaster


def _atomic_write_bytes(uri: str, data: bytes) -> None:
    try:
        from src.common import storage  # type: ignore[import-not-found]

        if hasattr(storage, "publish"):
            storage.publish(uri, data)
            return
    except ImportError:
        pass

    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_ex_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_parquet(df: pd.DataFrame, uri: str) -> None:
    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_pq_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_batch_explain(
    run_id: str | None = None,
    model_spec: str | None = None,
    cutoff: date | None = None,
    panel_version: str = "v1",
    with_saliency: bool = False,
    series_ids: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute C7 local.parquet + global.json and update LATEST.json explanations_uri."""
    latest_path = resolve_uri("f12://predictions/LATEST.json")
    latest_ptr: LatestPointer | None = None
    if latest_path.exists():
        latest_ptr = LatestPointer.from_dict(
            json.loads(latest_path.read_text(encoding="utf-8"))
        )

    resolved_run_id = run_id or (latest_ptr.run_id if latest_ptr else None)
    if resolved_run_id is None:
        raise ValueError("run_id must be provided when predictions/LATEST.json does not exist.")

    resolved_cutoff = cutoff or (
        date.fromisoformat(latest_ptr.cutoff) if latest_ptr else None
    )
    if resolved_cutoff is None:
        raise ValueError("cutoff must be provided when predictions/LATEST.json does not exist.")

    resolved_model = model_spec or (latest_ptr.model_version if latest_ptr else "champion")

    panel = pd.read_parquet(resolve_uri(f"f12://processed/panel/{panel_version}/panel.parquet"))

    if resolved_model == "champion":
        from src.registry.registry import get_champion

        rec = get_champion()
        forecaster = load_forecaster(rec.artifact_uri)
        model_version = rec.version
    elif resolve_uri(resolved_model).exists():
        forecaster = load_forecaster(resolved_model)
        model_version = getattr(forecaster, "version", resolved_model)
    else:
        from src.registry.registry import get_model

        rec = get_model(resolved_model)
        forecaster = load_forecaster(rec.artifact_uri)
        model_version = rec.version

    fc_path = resolve_uri(f"f12://predictions/{resolved_run_id}/forecasts.parquet")
    forecasts = pd.read_parquet(fc_path) if fc_path.exists() else None

    local_df, global_dict = explain_batch(
        model_version=model_version,
        cutoff=resolved_cutoff,
        series_ids=series_ids,
        model=forecaster,
        panel=panel,
        forecasts=forecasts,
    )
    validate_local_explanations(local_df, forecasts=forecasts)
    validate_global_explanations(global_dict)

    explanations_uri = f"f12://explanations/{resolved_run_id}/"
    _atomic_write_parquet(local_df, f"{explanations_uri}local.parquet")
    _atomic_write_bytes(
        f"{explanations_uri}global.json",
        (json.dumps(global_dict, indent=2) + "\n").encode("utf-8"),
    )

    if with_saliency:
        from src.explainability.fm_saliency import compute_context_saliency

        base_fm = getattr(forecaster, "base_forecaster", None) or forecaster
        saliency_df = compute_context_saliency(
            base_fm,
            panel,
            cutoff=resolved_cutoff,
            series_ids=series_ids,
            model_version=model_version,
        )
        _atomic_write_parquet(saliency_df, f"{explanations_uri}saliency.parquet")

    if latest_ptr is not None and latest_ptr.run_id == resolved_run_id:
        latest_ptr.explanations_uri = explanations_uri
        validate_latest_pointer(latest_ptr)
        _atomic_write_bytes(
            "f12://predictions/LATEST.json",
            (json.dumps(latest_ptr.to_dict(), indent=2) + "\n").encode("utf-8"),
        )
    elif latest_ptr is None:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ptr = LatestPointer(
            run_id=resolved_run_id,
            model_version=model_version,
            cutoff=resolved_cutoff.isoformat(),
            horizon=28,
            created_at=now_iso,
            forecasts_uri=f"f12://predictions/{resolved_run_id}/forecasts.parquet",
            explanations_uri=explanations_uri,
        )
        validate_latest_pointer(ptr)
        _atomic_write_bytes(
            "f12://predictions/LATEST.json",
            (json.dumps(ptr.to_dict(), indent=2) + "\n").encode("utf-8"),
        )

    return local_df, global_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish C7 batch explanations.")
    parser.add_argument("--run-id", default=None, help="Forecast run_id (defaults to LATEST.json).")
    parser.add_argument("--model", default=None, help="Model path, 'champion', or registry version.")
    parser.add_argument("--cutoff", default=None, help="Cutoff date YYYY-MM-DD.")
    parser.add_argument("--panel-version", default="v1", help="Panel version (default: v1).")
    parser.add_argument("--with-saliency", action="store_true", help="Also compute FM context saliency.")
    args = parser.parse_args()

    cutoff_date = date.fromisoformat(args.cutoff) if args.cutoff else None
    run_batch_explain(
        run_id=args.run_id,
        model_spec=args.model,
        cutoff=cutoff_date,
        panel_version=args.panel_version,
        with_saliency=args.with_saliency,
    )


if __name__ == "__main__":
    main()
