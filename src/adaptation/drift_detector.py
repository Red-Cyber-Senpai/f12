"""Error and covariate drift detector (A2.5 / C6)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.adaptation.shock_classifier import classify_shock
from src.contracts.adaptation import (
    CovariateDriftEvent,
    DriftReport,
    SeriesDriftEvent,
    validate_drift_report,
)

DEFAULT_PSI_COLUMNS: tuple[str, ...] = (
    "oil_price",
    "transactions",
    "temp_max_c",
    "precip_mm",
    "search_index",
    "onpromotion",
)


def compute_psi(baseline: Sequence[float] | np.ndarray, current: Sequence[float] | np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and current arrays."""
    base = np.asarray(baseline, dtype=np.float64)
    curr = np.asarray(current, dtype=np.float64)
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]
    if len(base) < 5 or len(curr) < 5 or np.std(base) == 0.0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(base, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts = np.histogram(base, bins=edges)[0] / len(base)
    curr_counts = np.histogram(curr, bins=edges)[0] / len(curr)

    eps = 1e-6
    base_pct = np.clip(base_counts, eps, None)
    curr_pct = np.clip(curr_counts, eps, None)
    return float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))


def detect_drift(
    errors: pd.DataFrame,
    panel: pd.DataFrame,
    as_of: date,
    config: dict[str, Any] | None = None,
) -> DriftReport:
    """Detect per-series error drift (ADWIN + Page-Hinkley) and covariate PSI drift."""
    from river.drift import ADWIN, PageHinkley

    cfg = config or {}
    share_thresh = float(cfg.get("share_series_drifting_threshold", 0.10))
    psi_thresh = float(cfg.get("covariate_psi_threshold", 0.25))
    recent_days = int(cfg.get("recent_window_days", 28))
    baseline_days = int(cfg.get("baseline_window_days", 180))
    adwin_delta = float(cfg.get("adwin_delta", 0.002))
    ph_min_instances = int(cfg.get("ph_min_instances", 10))
    ph_delta = float(cfg.get("ph_delta", 0.005))
    ph_threshold = float(cfg.get("ph_threshold", 20.0))
    psi_columns: Sequence[str] = cfg.get("psi_columns", DEFAULT_PSI_COLUMNS)

    as_of_date = pd.Timestamp(as_of).date()
    recent_start = as_of_date - timedelta(days=recent_days)
    baseline_start = recent_start - timedelta(days=baseline_days)

    # Filter strictly to date <= as_of (no future leakage)
    err_work = errors.copy()
    err_work["_date"] = pd.to_datetime(err_work["date"]).dt.date
    err_work = err_work[err_work["_date"] <= as_of_date].sort_values(["series_id", "_date"])

    model_version = (
        str(err_work["model_version"].iloc[0])
        if ("model_version" in err_work.columns and not err_work.empty)
        else "unknown"
    )

    evaluated_series: set[str] = set()
    drifting_series: set[str] = set()
    series_drift: list[SeriesDriftEvent] = []

    for sid, grp in err_work.groupby("series_id", sort=False):
        sid_str = str(sid)
        evaluated_series.add(sid_str)

        daily = grp.groupby("_date", as_index=False).agg(
            wql=("wql", "mean"),
            q50=("q50", "mean"),
            y=("y", "mean"),
        )
        daily["bias"] = daily["q50"] - daily["y"]

        adwin = ADWIN(delta=adwin_delta)
        ph = PageHinkley(
            min_instances=ph_min_instances,
            delta=ph_delta,
            threshold=ph_threshold,
        )

        adwin_hit_date: date | None = None
        ph_hit_date: date | None = None
        wql_vals = daily["wql"].to_numpy(dtype=np.float64)
        bias_vals = daily["bias"].to_numpy(dtype=np.float64)
        dates = daily["_date"].tolist()

        for d_val, wql_v, bias_v in zip(dates, wql_vals, bias_vals):
            adwin.update(float(wql_v))
            if adwin.drift_detected and d_val > recent_start:
                adwin_hit_date = d_val

            ph.update(float(bias_v))
            if ph.drift_detected and d_val > recent_start:
                ph_hit_date = d_val

        if adwin_hit_date is not None:
            drifting_series.add(sid_str)
            recent_wql = float(np.mean(wql_vals[-min(len(wql_vals), 7) :]))
            base_wql = float(np.mean(wql_vals[: max(1, len(wql_vals) - 7)]))
            severity = max(0.0, recent_wql - base_wql)
            series_drift.append(
                SeriesDriftEvent(
                    series_id=sid_str,
                    detector="adwin_wql",
                    detected_on=adwin_hit_date.isoformat(),
                    severity=round(severity, 4),
                )
            )

        if ph_hit_date is not None:
            drifting_series.add(sid_str)
            recent_bias = float(np.mean(np.abs(bias_vals[-min(len(bias_vals), 7) :])))
            base_bias = float(np.mean(np.abs(bias_vals[: max(1, len(bias_vals) - 7)])))
            severity = max(0.0, recent_bias - base_bias)
            series_drift.append(
                SeriesDriftEvent(
                    series_id=sid_str,
                    detector="page_hinkley_bias",
                    detected_on=ph_hit_date.isoformat(),
                    severity=round(severity, 4),
                )
            )

    share_series_drifting = (
        float(len(drifting_series) / len(evaluated_series))
        if evaluated_series
        else 0.0
    )

    # Covariate PSI drift
    pan_work = panel.copy()
    pan_work["_date"] = pd.to_datetime(pan_work["date"]).dt.date
    pan_work = pan_work[pan_work["_date"] <= as_of_date]

    recent_pan = pan_work[
        (pan_work["_date"] > recent_start) & (pan_work["_date"] <= as_of_date)
    ]
    baseline_pan = pan_work[
        (pan_work["_date"] > baseline_start) & (pan_work["_date"] <= recent_start)
    ]

    covariate_drift: list[CovariateDriftEvent] = []
    for col in psi_columns:
        if col in pan_work.columns:
            psi_val = compute_psi(
                baseline_pan[col].to_numpy(dtype=np.float64),
                recent_pan[col].to_numpy(dtype=np.float64),
            )
            covariate_drift.append(
                CovariateDriftEvent(column=col, psi=round(psi_val, 4))
            )

    reasons: list[str] = []
    if share_series_drifting > share_thresh:
        reasons.append(f"share_series_drifting>{share_thresh:.2f}")
    if any(c.psi > psi_thresh for c in covariate_drift):
        reasons.append(f"covariate_psi>{psi_thresh:.2f}")

    trigger = len(reasons) > 0
    trigger_reason = "; ".join(reasons) if reasons else "none"

    report = DriftReport(
        as_of=as_of_date.isoformat(),
        model_version=model_version,
        series_drift=series_drift,
        covariate_drift=covariate_drift,
        share_series_drifting=round(share_series_drifting, 4),
        trigger=trigger,
        trigger_reason=trigger_reason,
    )
    history = cfg.get("report_history", [])
    shock_class, persistence_windows = classify_shock(
        [*history, report],
        drift_share_threshold=share_thresh,
    )
    report.shock_class = shock_class
    report.persistence_windows = persistence_windows
    validate_drift_report(report)
    return report


class MultiSignalDriftDetector:
    """Legacy stub kept for backwards compatibility with src.adaptation.__init__."""


__all__ = ["DEFAULT_PSI_COLUMNS", "MultiSignalDriftDetector", "compute_psi", "detect_drift"]
