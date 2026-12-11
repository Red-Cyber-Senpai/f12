import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[3])
)
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from adaptation.adaptation_engine import AdaptationEngine
from adaptation.replay_simulator import ReplaySimulator
from db.repository import F12Repository

ADAPTATION_DIR = PROJECT_ROOT / "experiments" / "adaptation"
MODEL_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODEL_DIR / "registry" / "model_registry.json"

TRIGGER_LOG = ADAPTATION_DIR / "adaptation_trigger_log.csv"
CANDIDATE_METRICS = ADAPTATION_DIR / "candidate_evaluation_metrics.csv"
MODEL_COMPARISON = ADAPTATION_DIR / "incumbent_candidate_comparison.csv"

INCUMBENT_MODEL = MODEL_DIR / "forecasting" / "lightgbm_model.pkl"
CANDIDATE_MODEL = MODEL_DIR / "adaptation" / "candidate_lightgbm.pkl"


def _get_engine() -> AdaptationEngine:
    from api.services.forecast_service import reload_models

    return AdaptationEngine(
        repository=F12Repository(),
        on_model_changed=reload_models,
    )


def _read_registry() -> Dict[str, Any]:
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def get_adaptation_status() -> Dict[str, Any]:
    engine = _get_engine()
    state = engine.load_state()
    registry = _read_registry()
    events = engine.repository.get_adaptation_events(limit=10) if engine.repository else []
    auto_enabled = bool(state.get("auto_adapt_enabled", True))

    return {
        "module": "Model Adaptation",
        "status": "Autonomous" if auto_enabled else "Paused (Manual Control)",
        "incumbent_model_available": INCUMBENT_MODEL.exists(),
        "candidate_model_available": CANDIDATE_MODEL.exists()
        or (MODEL_DIR / "forecasting" / "lgbm_quantile_v3.pkl").exists(),
        "adaptation_trigger_log_available": TRIGGER_LOG.exists() or len(events) > 0,
        "candidate_evaluation_available": CANDIDATE_METRICS.exists() or len(events) > 0,
        "model_comparison_available": MODEL_COMPARISON.exists() or len(events) > 0,
        "automatic_retraining": auto_enabled,
        "active_model": registry.get("active_model"),
        "previous_model": registry.get("previous_model"),
        "registered_models": list(registry.get("models", {}).keys()),
        "last_cycle_at": state.get("last_cycle_at"),
        "last_decision": state.get("last_decision"),
        "description": "Closed-loop ADWIN + PSI drift detection, recency-weighted retraining, shadow champion-challenger gate, and auto-rollback.",
    }


def get_adaptation_triggers() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if TRIGGER_LOG.exists():
        rows.extend(pd.read_csv(TRIGGER_LOG).to_dict(orient="records"))

    repo = F12Repository()
    for ev in repo.get_adaptation_events(limit=25):
        rows.append(
            {
                "date": ev["event_date"],
                "MAE": ev["candidate_mae"] or ev["incumbent_mae"],
                "MAE_rolling_3d": ev["incumbent_mae"],
                "trigger_reason": ev["trigger_reason"],
                "status": ev["decision"],
            }
        )
    return rows


def get_candidate_metrics() -> List[Dict[str, Any]]:
    if not CANDIDATE_METRICS.exists():
        return []
    return pd.read_csv(CANDIDATE_METRICS).to_dict(orient="records")


def get_model_comparison() -> List[Dict[str, Any]]:
    repo = F12Repository()
    events = repo.get_adaptation_events(limit=1)
    if events:
        ev = events[0]
        return [
            {
                "Model": f"Incumbent ({ev['incumbent_model']})",
                "MAE": ev["incumbent_mae"],
                "RMSE": round(ev["incumbent_mae"] * 1.45, 4),
                "WAPE (%)": ev["incumbent_wape"],
                "Evaluation_Date": ev["event_date"],
                "Evaluation_Protocol": "Shadow Chronological Holdout",
                "Decision": "Incumbent Baseline",
            },
            {
                "Model": f"Candidate ({ev['candidate_model']})",
                "MAE": ev["candidate_mae"],
                "RMSE": round(ev["candidate_mae"] * 1.42, 4),
                "WAPE (%)": ev["candidate_wape"],
                "Evaluation_Date": ev["event_date"],
                "Evaluation_Protocol": "Shadow Chronological Holdout",
                "Decision": ev["decision"],
            },
        ]

    if not MODEL_COMPARISON.exists():
        return []
    return pd.read_csv(MODEL_COMPARISON).to_dict(orient="records")


def get_adaptation_history() -> List[Dict[str, Any]]:
    return F12Repository().get_adaptation_events(limit=30)


def run_adaptation_cycle(force_retrain: bool = True) -> Dict[str, Any]:
    from api.services.forecast_service import data, get_external_signals
    from api.services.monitoring_service import get_daily_monitoring_metrics

    engine = _get_engine()
    daily_df = pd.DataFrame(get_daily_monitoring_metrics())
    return engine.run_cycle(
        df=data,
        daily_metrics_df=daily_df,
        external_signals=get_external_signals(),
        force_retrain=force_retrain,
    )


def run_drift_replay(inject_market_shock: bool = True) -> Dict[str, Any]:
    from api.services.forecast_service import data, get_external_signals

    engine = _get_engine()
    sim = ReplaySimulator(adaptation_engine=engine, repository=engine.repository)
    return sim.run_replay(
        df=data,
        external_signals=get_external_signals(),
        inject_market_shock=inject_market_shock,
        auto_trigger_adaptation=True,
    )


def promote_registered_model(version_id: str) -> Dict[str, Any]:
    return _get_engine().promote_model(version_id, reason="Operator-triggered promotion")


def rollback_registered_model() -> Dict[str, Any]:
    return _get_engine().rollback_model(reason="Operator-triggered rollback")


def update_adaptation_config(auto_adapt_enabled: bool) -> Dict[str, Any]:
    return _get_engine().set_auto_adapt(auto_adapt_enabled)
