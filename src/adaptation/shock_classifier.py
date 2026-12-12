"""Shock classifier for distinguishing transient vs. persistent drift (A4.4 / D2)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.contracts.adaptation import DriftReport


def _extract_field(item: dict[str, Any] | DriftReport, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def classify_shock(
    report_history: Sequence[dict[str, Any] | DriftReport],
    drift_share_threshold: float = 0.10,
    min_persistent_windows: int = 2,
) -> tuple[str, int]:
    """Classify drift shock as 'none', 'transient', or 'persistent'."""
    if not report_history:
        return "none", 0

    latest = report_history[-1]
    latest_trigger = bool(
        _extract_field(latest, "trigger", _extract_field(latest, "drift_detected", False))
    )
    latest_share = float(
        _extract_field(latest, "share_series_drifting", _extract_field(latest, "drift_share", 0.0))
    )

    if not latest_trigger and latest_share < drift_share_threshold:
        return "none", 0

    # Count consecutive recent windows with drift_share >= drift_share_threshold (or trigger=True)
    consec_items: list[dict[str, Any] | DriftReport] = []
    for item in reversed(report_history):
        trig = bool(_extract_field(item, "trigger", _extract_field(item, "drift_detected", False)))
        share = float(_extract_field(item, "share_series_drifting", _extract_field(item, "drift_share", 0.0)))
        if trig or share >= drift_share_threshold:
            consec_items.append(item)
        else:
            break

    persistence_windows = len(consec_items)
    if persistence_windows >= min_persistent_windows:
        biases = [_extract_field(it, "mean_bias", None) for it in consec_items]
        valid_biases = [float(b) for b in biases if b is not None and float(b) != 0.0]
        if not valid_biases:
            return "persistent", persistence_windows
        signs = np.sign(valid_biases)
        if abs(float(np.mean(signs))) >= 0.8:
            return "persistent", persistence_windows

    return "transient", persistence_windows


__all__ = ["classify_shock"]
