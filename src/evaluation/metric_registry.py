"""Canonical metric registry for F12 v4 (PLAN_V4.md §3.B.1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.contracts.api import MetricEntry, MetricPayload


@dataclass(frozen=True)
class MetricDefinition:
    id: str
    label: str
    unit: str
    direction: Literal["lower", "closer_to_80", "closer_to_0", "informational"]
    applies_to: Literal["all", "walmart"]
    required_cols: tuple[str, ...]


METRIC_REGISTRY: dict[str, MetricDefinition] = {
    "mae": MetricDefinition("mae", "MAE", "units", "lower", "all", ("y", "q50")),
    "wape": MetricDefinition("wape", "WAPE", "%", "lower", "all", ("y", "q50")),
    "smape": MetricDefinition("smape", "sMAPE", "%", "lower", "all", ("y", "q50")),
    "wql": MetricDefinition("wql", "WQL", "ratio", "lower", "all", ("y", "q10", "q50", "q90")),
    "coverage_80": MetricDefinition("coverage_80", "80% coverage", "%", "closer_to_80", "all", ("y", "q10", "q90")),
    "bias": MetricDefinition("bias", "Bias", "%", "closer_to_0", "all", ("y", "q50")),
    "mase": MetricDefinition("mase", "MASE", "ratio", "lower", "all", ("y", "q50", "scale")),
    "wmae": MetricDefinition("wmae", "WMAE", "units", "lower", "walmart", ("y", "q50", "weight")),
    "interval_width": MetricDefinition("interval_width", "Mean width", "units", "informational", "all", ("q10", "q90")),
}


def _pinball_mean(df: pd.DataFrame) -> np.ndarray:
    if "pinball_mean" in df.columns:
        return df["pinball_mean"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    qs = [(0.1, df["q10"].to_numpy(dtype=float)), (0.5, df["q50"].to_numpy(dtype=float)), (0.9, df["q90"].to_numpy(dtype=float))]
    losses = []
    for q, q_hat in qs:
        diff = y - q_hat
        losses.append(np.maximum(q * diff, (q - 1.0) * diff))
    return np.mean(losses, axis=0)


def compute_metric(metric_id: str, df: pd.DataFrame, dataset: str = "favorita") -> MetricEntry:
    defn = METRIC_REGISTRY[metric_id]
    if defn.applies_to == "walmart" and dataset != "walmart":
        return MetricEntry(value=None, unit=defn.unit, status="not_applicable", reason="undefined_for_dataset")
    if df is None or len(df) == 0:
        return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason="insufficient_data")

    missing = [c for c in defn.required_cols if c not in df.columns]
    if missing:
        return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason=f"missing_columns:{missing[0]}")

    if metric_id == "mae":
        ae = df["ae"].to_numpy(dtype=float) if "ae" in df.columns else np.abs(df["y"].to_numpy(dtype=float) - df["q50"].to_numpy(dtype=float))
        return MetricEntry(value=float(np.mean(ae)), unit=defn.unit, status="ok")

    if metric_id == "wape":
        abs_y = df["abs_y"].to_numpy(dtype=float) if "abs_y" in df.columns else np.abs(df["y"].to_numpy(dtype=float))
        denom = float(np.sum(abs_y))
        if denom == 0.0:
            return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason="zero_denominator")
        ae = df["ae"].to_numpy(dtype=float) if "ae" in df.columns else np.abs(df["y"].to_numpy(dtype=float) - df["q50"].to_numpy(dtype=float))
        return MetricEntry(value=float(np.sum(ae) / denom), unit=defn.unit, status="ok")

    if metric_id == "smape":
        if "smape_term" in df.columns:
            return MetricEntry(value=float(np.mean(df["smape_term"].to_numpy(dtype=float))), unit=defn.unit, status="ok")
        y = df["y"].to_numpy(dtype=float)
        q50 = df["q50"].to_numpy(dtype=float)
        denom = np.abs(y) + np.abs(q50)
        num = 2.0 * np.abs(y - q50)
        terms = np.where(denom == 0.0, 0.0, num / denom)
        return MetricEntry(value=float(np.mean(terms)), unit=defn.unit, status="ok")

    if metric_id == "wql":
        abs_y = df["abs_y"].to_numpy(dtype=float) if "abs_y" in df.columns else np.abs(df["y"].to_numpy(dtype=float))
        denom = float(np.sum(abs_y))
        if denom == 0.0:
            return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason="zero_denominator")
        pb = _pinball_mean(df)
        return MetricEntry(value=float(np.sum(pb) / denom), unit=defn.unit, status="ok")

    if metric_id == "coverage_80":
        if "covered_80" in df.columns:
            return MetricEntry(value=float(np.mean(df["covered_80"].to_numpy(dtype=float))), unit=defn.unit, status="ok")
        y = df["y"].to_numpy(dtype=float)
        cov = (y >= df["q10"].to_numpy(dtype=float)) & (y <= df["q90"].to_numpy(dtype=float))
        return MetricEntry(value=float(np.mean(cov)), unit=defn.unit, status="ok")

    if metric_id == "bias":
        abs_y = df["abs_y"].to_numpy(dtype=float) if "abs_y" in df.columns else np.abs(df["y"].to_numpy(dtype=float))
        denom = float(np.sum(abs_y))
        if denom == 0.0:
            return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason="zero_denominator")
        diff = df["q50"].to_numpy(dtype=float) - df["y"].to_numpy(dtype=float)
        return MetricEntry(value=float(np.sum(diff) / denom), unit=defn.unit, status="ok")

    if metric_id == "mase":
        scale = df["scale"].to_numpy(dtype=float)
        valid = scale > 0.0
        if not np.any(valid):
            return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason="zero_denominator")
        ae = np.abs(df["y"].to_numpy(dtype=float) - df["q50"].to_numpy(dtype=float))
        return MetricEntry(value=float(np.mean(ae[valid] / scale[valid])), unit=defn.unit, status="ok")

    if metric_id == "wmae":
        w = df["weight"].to_numpy(dtype=float)
        denom = float(np.sum(w))
        if denom == 0.0:
            return MetricEntry(value=None, unit=defn.unit, status="unavailable", reason="zero_denominator")
        ae = np.abs(df["y"].to_numpy(dtype=float) - df["q50"].to_numpy(dtype=float))
        return MetricEntry(value=float(np.sum(w * ae) / denom), unit=defn.unit, status="ok")

    if metric_id == "interval_width":
        width = df["q90"].to_numpy(dtype=float) - df["q10"].to_numpy(dtype=float)
        return MetricEntry(value=float(np.mean(width)), unit=defn.unit, status="ok")

    raise KeyError(f"Unknown metric: {metric_id}")


def build_metric_payload(
    df: pd.DataFrame,
    *,
    dataset: str = "favorita",
    scope: Literal["latest_run", "backtest_mean", "holdout", "selection"] = "latest_run",
    run_id: str | None = None,
) -> MetricPayload:
    n_rows = int(len(df)) if df is not None else 0
    n_series = int(df["series_id"].nunique()) if (df is not None and "series_id" in df.columns) else 0
    metrics = {mid: compute_metric(mid, df, dataset=dataset) for mid in METRIC_REGISTRY}
    return MetricPayload(
        scope=scope,
        dataset=dataset,
        run_id=run_id,
        n_series=n_series,
        n_rows=n_rows,
        metrics=metrics,
    )
