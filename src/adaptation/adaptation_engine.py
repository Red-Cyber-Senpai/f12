"""Self-evolving adaptation engine with promotion gate (A2.6 / C6 / C4)."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.contracts.adaptation import (
    ADAPTATION_STRATEGIES,
    AdaptationDecision,
    DriftReport,
    validate_adaptation_decision,
)
from src.contracts.registry import ModelRecord
from src.registry.registry import get_champion, promote, register

DECISIONS_URI = "f12://registry/decisions.jsonl"


def _resolve_decisions_path(uri: str = DECISIONS_URI) -> Path:
    if uri.startswith("f12://"):
        rel = uri[len("f12://") :].lstrip("/")
        try:
            from src.common import storage  # type: ignore[import-not-found]

            if hasattr(storage, "resolve"):
                return Path(storage.resolve(uri))
            if hasattr(storage, "resolve_uri"):
                return Path(storage.resolve_uri(uri))
        except ImportError:
            pass
        data_root = os.environ.get("F12_DATA_ROOT")
        if data_root:
            return Path(data_root) / rel
        raise RuntimeError(
            f"Cannot resolve '{uri}': src.common.storage is not available and F12_DATA_ROOT is not set."
        )
    return Path(uri)


def _append_decision(decision: AdaptationDecision, uri: str = DECISIONS_URI) -> None:
    line = json.dumps(decision.to_dict()) + "\n"
    dest = _resolve_decisions_path(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.read_text(encoding="utf-8") if dest.exists() else ""
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_dec_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(existing + line)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def select_strategy(drift_report: DriftReport, config: dict[str, Any] | None = None) -> str:
    """Map drift severity to a valid C6 strategy in ADAPTATION_STRATEGIES."""
    if not drift_report.trigger:
        return "auto"

    cfg = config or {}
    severe_share = float(cfg.get("severe_share_threshold", 0.35))
    moderate_share = float(cfg.get("moderate_share_threshold", 0.20))

    if drift_report.share_series_drifting >= severe_share:
        strategy = "chronos_finetune"
    elif drift_report.share_series_drifting >= moderate_share:
        strategy = "lgbm_refit"
    else:
        strategy = "adapter_refit"

    if strategy not in ADAPTATION_STRATEGIES:
        return "auto"
    return strategy


def _default_eval_wql_and_cov(
    model: Any,
    panel: pd.DataFrame,
    as_of: date,
) -> dict[str, float]:
    from datetime import timedelta

    from src.forecasting.features import mask_panel_for_inference

    if getattr(model, "name", None) == "ensemble" and not getattr(model, "components", None):
        return {"wql": 1.0, "coverage_80": 0.80}

    eval_cutoff = as_of - timedelta(days=28)
    inf_panel = mask_panel_for_inference(panel, cutoff=eval_cutoff, horizon=28)
    preds = model.predict(inf_panel, cutoff=eval_cutoff, horizon=28)
    act = panel.copy()
    act["_date"] = pd.to_datetime(act["date"]).dt.date
    preds["_date"] = pd.to_datetime(preds["date"]).dt.date
    merged = preds.merge(act[["series_id", "_date", "sales"]], on=["series_id", "_date"])

    y = merged["sales"].to_numpy(dtype=np.float64)
    q10 = merged["q10"].to_numpy(dtype=np.float64)
    q50 = merged["q50"].to_numpy(dtype=np.float64)
    q90 = merged["q90"].to_numpy(dtype=np.float64)

    losses = []
    for alpha, q in ((0.1, q10), (0.5, q50), (0.9, q90)):
        diff = y - q
        pinball = np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)
        losses.append(2.0 * np.mean(pinball))
    wql = float(np.mean(losses) / max(float(np.mean(np.abs(y))), 1e-6))
    cov = float(np.mean((y >= q10) & (y <= q90)))
    return {"wql": round(wql, 4), "coverage_80": round(cov, 4)}


def run_adaptation(
    drift_report: DriftReport,
    panel: pd.DataFrame,
    as_of: date,
    *,
    champion_model: Any = None,
    challenger_builder: Callable[[str, pd.DataFrame, date], tuple[Any, str]] | None = None,
    eval_fn: Callable[[Any, pd.DataFrame, date], dict[str, float]] | None = None,
    out_challenger: list[Any] | None = None,
    config: dict[str, Any] | None = None,
) -> AdaptationDecision:
    """Run drift-triggered adaptation, gate evaluation, and conditional promotion."""
    t0 = time.monotonic()
    cfg = config or {}
    min_wql_gain = float(cfg.get("min_wql_gain", 0.02))
    cov_band = list(cfg.get("coverage_band", [0.72, 0.88]))
    dry_run = bool(cfg.get("dry_run", False))
    persist = bool(cfg.get("persist_decision", True))

    as_of_date = pd.Timestamp(as_of).date()
    as_of_str = as_of_date.isoformat()
    decision_id = f"dec-{uuid.uuid4().hex[:8]}"
    strategy = select_strategy(drift_report, config=cfg)

    # Filter panel strictly to date <= as_of (no future leakage)
    pan_work = panel.copy()
    pan_work["_date"] = pd.to_datetime(pan_work["date"]).dt.date
    train_panel = pan_work[pan_work["_date"] <= as_of_date].drop(columns=["_date"])

    try:
        incumbent_rec = get_champion()
        incumbent_version = incumbent_rec.version
        incumbent_metrics = dict(incumbent_rec.metrics)
    except RuntimeError:
        incumbent_version = drift_report.model_version
        incumbent_metrics = {"wql": 1.0, "coverage_80": 0.80}

    gate = {
        "min_wql_gain": min_wql_gain,
        "coverage_band": cov_band,
        "max_family_regression": float(cfg.get("max_family_regression", 0.10)),
    }

    if not drift_report.trigger:
        decision = AdaptationDecision(
            decision_id=decision_id,
            as_of=as_of_str,
            trigger="none",
            strategy=strategy,
            incumbent_version=incumbent_version,
            candidate_version=incumbent_version,
            incumbent_metrics=incumbent_metrics,
            candidate_metrics=incumbent_metrics,
            gate=gate,
            promoted=False,
            reason="no drift triggered",
            dry_run=dry_run,
            duration_s=round(time.monotonic() - t0, 3),
        )
        validate_adaptation_decision(decision)
        if persist and not dry_run:
            _append_decision(decision)
        return decision

    evaluator = eval_fn or _default_eval_wql_and_cov
    if champion_model is not None:
        incumbent_metrics = evaluator(champion_model, train_panel, as_of_date)

    if challenger_builder is not None:
        challenger_model, candidate_version = challenger_builder(
            strategy, train_panel, as_of_date
        )
    else:
        from src.forecasting.factory import build_forecaster

        candidate_version = f"{strategy}-{as_of_str}-{uuid.uuid4().hex[:4]}"
        # Fall back to self-contained LGBMQuantileForecaster when no live EnsembleRouter components are attached
        challenger_model = build_forecaster("lgbm_quantile", version=candidate_version)
        challenger_model.fit(train_panel, train_end=as_of_date)

    candidate_metrics = evaluator(challenger_model, train_panel, as_of_date)

    inc_wql = float(incumbent_metrics.get("wql", 1.0))
    cand_wql = float(candidate_metrics.get("wql", 1.0))
    wql_gain = inc_wql - cand_wql
    cand_cov = float(candidate_metrics.get("coverage_80", 0.80))
    cov_ok = cov_band[0] <= cand_cov <= cov_band[1]
    passed_gate = (wql_gain >= min_wql_gain) and cov_ok

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not dry_run:
        rec = ModelRecord(
            version=candidate_version,
            model_type=strategy,
            artifact_uri=f"f12://models/{strategy}/{candidate_version}/",
            panel_version=str(cfg.get("panel_version", "v1")),
            train_end=as_of_str,
            parent_version=incumbent_version,
            status="challenger" if passed_gate else "rejected",
            metrics=candidate_metrics,
            created_at=now_iso,
            notes=f"adaptation {decision_id} ({strategy})",
        )
        register(rec)
        if passed_gate:
            promote(candidate_version, reason=f"{decision_id}: wql_gain={wql_gain:.4f}")
            if out_challenger is not None:
                out_challenger.append(challenger_model)

    reason = (
        f"wql_gain={wql_gain:.4f} >= {min_wql_gain}, coverage_80={cand_cov:.3f} in {cov_band}"
        if passed_gate
        else f"gate failed: wql_gain={wql_gain:.4f} (min {min_wql_gain}), coverage_80={cand_cov:.3f}"
    )

    decision = AdaptationDecision(
        decision_id=decision_id,
        as_of=as_of_str,
        trigger=drift_report.trigger_reason,
        strategy=strategy,
        incumbent_version=incumbent_version,
        candidate_version=candidate_version,
        incumbent_metrics=incumbent_metrics,
        candidate_metrics=candidate_metrics,
        gate=gate,
        promoted=bool(passed_gate and not dry_run),
        reason=reason,
        dry_run=dry_run,
        duration_s=round(time.monotonic() - t0, 3),
    )
    validate_adaptation_decision(decision)
    if persist and not dry_run:
        _append_decision(decision)
    return decision


__all__ = ["DECISIONS_URI", "run_adaptation", "select_strategy"]
