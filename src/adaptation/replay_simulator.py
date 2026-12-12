"""Historical replay simulator comparing static vs. adaptive champion (A2.7)."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.adaptation.adaptation_engine import run_adaptation
from src.adaptation.drift_detector import detect_drift
from src.contracts.adaptation import (
    AdaptationDecision,
    DriftReport,
    validate_adaptation_decision,
    validate_drift_report,
)
from src.contracts.forecasting import HORIZON
from src.forecasting.base import resolve_uri
from src.forecasting.features import mask_panel_for_inference

REPLAY_START = date(2015, 7, 1)
REPLAY_END = date(2017, 7, 18)


def _atomic_write_text(uri: str, text: str) -> None:
    dest = resolve_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_rep_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, dest)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _score_forecasts(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    fc = forecasts.copy()
    fc["_date"] = pd.to_datetime(fc["date"]).dt.date
    act = actuals.copy()
    act["_date"] = pd.to_datetime(act["date"]).dt.date
    target_col = "sales" if "sales" in act.columns else "unit_sales"
    merged = fc.merge(
        act[["series_id", "_date", target_col]].rename(columns={target_col: "y"}),
        on=["series_id", "_date"],
        how="inner",
    )
    if merged.empty:
        return merged

    y = merged["y"].to_numpy(dtype=np.float64)
    q10 = merged["q10"].to_numpy(dtype=np.float64)
    q50 = merged["q50"].to_numpy(dtype=np.float64)
    q90 = merged["q90"].to_numpy(dtype=np.float64)

    pinballs = []
    for alpha, q in ((0.1, q10), (0.5, q50), (0.9, q90)):
        diff = y - q
        pb = np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)
        pinballs.append(2.0 * pb)
    denom = np.maximum(np.mean(np.abs(y)), 1e-6)
    merged["wql"] = np.mean(pinballs, axis=0) / denom
    merged["ae"] = np.abs(y - q50)
    merged["covered_80"] = (y >= q10) & (y <= q90)
    return merged


def run_replay(
    panel: pd.DataFrame,
    initial_model: Any,
    *,
    cutoffs: Sequence[date] | None = None,
    start: date = REPLAY_START,
    end: date = REPLAY_END,
    step_days: int = 7,
    horizon: int = HORIZON,
    run_id: str | None = None,
    challenger_builder: Callable[[str, pd.DataFrame, date], tuple[Any, str]] | None = None,
    eval_fn: Callable[[Any, pd.DataFrame, date], dict[str, float]] | None = None,
    preserve_champion: bool = False,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Walk forward across cutoffs comparing static vs. drift-triggered adaptive tracks."""
    cfg = config or {}
    if cutoffs is None:
        cutoff_list: list[date] = []
        cur = pd.Timestamp(start).date()
        end_d = pd.Timestamp(end).date()
        while cur <= end_d:
            cutoff_list.append(cur)
            cur += timedelta(days=step_days)
    else:
        cutoff_list = sorted(pd.Timestamp(c).date() for c in cutoffs)

    if not cutoff_list:
        raise ValueError("No replay cutoffs provided.")

    now_utc = datetime.now(timezone.utc)
    resolved_run_id = run_id or f"replay-{now_utc.strftime('%Y%m%dT%H%M')}"

    pan_work = panel.copy()
    pan_work["_date"] = pd.to_datetime(pan_work["date"]).dt.date

    static_model = copy.deepcopy(initial_model)
    adaptive_model = copy.deepcopy(initial_model)

    initial_champion_version: str | None = None
    if preserve_champion:
        try:
            from src.registry.registry import get_champion

            initial_champion_version = get_champion().version
        except RuntimeError:
            initial_champion_version = None

    static_eval_rows: list[pd.DataFrame] = []
    adaptive_eval_rows: list[pd.DataFrame] = []
    adaptive_history_errors: list[pd.DataFrame] = []
    drift_reports: list[DriftReport] = []
    decisions: list[AdaptationDecision] = []

    try:
        for c_date in cutoff_list:
            # Strict temporal discipline: only rows <= c_date for model input & drift detection
            obs_panel = pan_work[pan_work["_date"] <= c_date].drop(columns=["_date"])

            # Realize errors from previous adaptive forecasts whose target dates <= c_date
            if adaptive_eval_rows:
                past_fc = pd.concat(adaptive_eval_rows, ignore_index=True)
                past_fc_realized = past_fc[pd.to_datetime(past_fc["date"]).dt.date <= c_date]
                if not past_fc_realized.empty:
                    err_df = _score_forecasts(past_fc_realized, obs_panel)
                    if not err_df.empty:
                        adaptive_history_errors = [err_df]

            if adaptive_history_errors:
                report = detect_drift(
                    adaptive_history_errors[0], obs_panel, as_of=c_date, config=cfg
                )
                validate_drift_report(report)
                drift_reports.append(report)
                _atomic_write_text(
                    f"f12://monitoring/drift/{c_date.isoformat()}.json",
                    json.dumps(report.to_dict(), indent=2) + "\n",
                )

                if report.trigger:
                    promoted_holder: list[Any] = []
                    decision = run_adaptation(
                        report,
                        obs_panel,
                        as_of=c_date,
                        champion_model=adaptive_model,
                        challenger_builder=challenger_builder,
                        eval_fn=eval_fn,
                        out_challenger=promoted_holder,
                        config=cfg,
                    )
                    validate_adaptation_decision(decision)
                    decisions.append(decision)
                    if decision.promoted and promoted_holder:
                        adaptive_model = promoted_holder[0]

            # Forecast forward from c_date for both tracks using leakage-safe masked panel
            inf_panel = mask_panel_for_inference(
                panel, cutoff=c_date, horizon=horizon
            )
            s_fc = static_model.predict(inf_panel, cutoff=c_date, horizon=horizon)
            a_fc = adaptive_model.predict(inf_panel, cutoff=c_date, horizon=horizon)
            static_eval_rows.append(s_fc)
            adaptive_eval_rows.append(a_fc)
    finally:
        if preserve_champion and initial_champion_version is not None:
            from src.registry.registry import promote

            promote(initial_champion_version, reason="restore champion after historical replay")

    # Score both tracks against full panel actuals
    s_all = _score_forecasts(pd.concat(static_eval_rows, ignore_index=True), panel)
    a_all = _score_forecasts(pd.concat(adaptive_eval_rows, ignore_index=True), panel)

    summary_rows = [
        {
            "policy": "static",
            "mean_wql": float(s_all["wql"].mean()) if not s_all.empty else 0.0,
            "mean_ae": float(s_all["ae"].mean()) if not s_all.empty else 0.0,
            "coverage_80": float(s_all["covered_80"].mean()) if not s_all.empty else 0.0,
            "drift_triggers": 0,
            "promotions": 0,
        },
        {
            "policy": "adaptive",
            "mean_wql": float(a_all["wql"].mean()) if not a_all.empty else 0.0,
            "mean_ae": float(a_all["ae"].mean()) if not a_all.empty else 0.0,
            "coverage_80": float(a_all["covered_80"].mean()) if not a_all.empty else 0.0,
            "drift_triggers": sum(1 for r in drift_reports if r.trigger),
            "promotions": sum(1 for d in decisions if d.promoted),
        },
    ]
    summary_df = pd.DataFrame(summary_rows)

    base_uri = f"f12://experiments/replay/{resolved_run_id}"
    _atomic_write_text(f"{base_uri}/summary.csv", summary_df.to_csv(index=False))
    if decisions:
        dec_lines = "\n".join(json.dumps(d.to_dict()) for d in decisions) + "\n"
        _atomic_write_text(f"{base_uri}/decisions.jsonl", dec_lines)

    result = {
        "run_id": resolved_run_id,
        "summary": summary_rows,
        "drift_reports": drift_reports,
        "decisions": decisions,
        "static_errors": s_all,
        "adaptive_errors": a_all,
    }
    _atomic_write_text(
        f"{base_uri}/summary.json",
        json.dumps({"run_id": resolved_run_id, "summary": summary_rows}, indent=2) + "\n",
    )
    return result


__all__ = ["REPLAY_END", "REPLAY_START", "run_replay"]
