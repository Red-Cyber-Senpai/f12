"""Adaptation package (drift detection and self-evolving adaptation engine)."""

from src.adaptation.adaptation_engine import run_adaptation, select_strategy
from src.adaptation.drift_detector import compute_psi, detect_drift

__all__ = [
    "compute_psi",
    "detect_drift",
    "run_adaptation",
    "select_strategy",
]
