"""Adaptation package (drift detection and self-evolving adaptation engine)."""

from src.adaptation.adaptation_engine import run_adaptation, select_strategy
from src.adaptation.drift_detector import compute_psi, detect_drift
from src.adaptation.replay_simulator import run_replay

__all__ = [
    "compute_psi",
    "detect_drift",
    "run_adaptation",
    "run_replay",
    "select_strategy",
]
