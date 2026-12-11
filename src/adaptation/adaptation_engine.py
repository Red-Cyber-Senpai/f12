from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd

from src.adaptation.drift_detector import MultiSignalDriftDetector
from src.forecasting.conformal_calibrator import ConformalCalibrator, pinball_loss
from src.forecasting.lgbm_quantile_forecaster import (
    FULL_V3_FEATURES,
    LGBMQuantileForecaster,
    prepare_training_frame,
)
from src.forecasting.residual_adapter import CovariateResidualAdapter

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)

REGISTRY_PATH = PROJECT_ROOT / "models" / "registry" / "model_registry.json"
ADAPTATION_STATE_PATH = PROJECT_ROOT / "models" / "registry" / "adaptation_state.json"


def _compute_metrics(y_true: np.ndarray, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p50 = np.asarray(q50, dtype=float)
    p10 = np.asarray(q10, dtype=float)
    p90 = np.asarray(q90, dtype=float)
    mae = float(np.mean(np.abs(y - p50))) if len(y) else 0.0
    rmse = float(np.sqrt(np.mean((y - p50) ** 2))) if len(y) else 0.0
    denom = float(np.sum(np.abs(y)))
    wape = float(100.0 * np.sum(np.abs(y - p50)) / denom) if denom > 0 else 0.0
    pb = float(
        (pinball_loss(y, p10, 0.1) + pinball_loss(y, p50, 0.5) + pinball_loss(y, p90, 0.9))
        / 3.0
    )
    cov = float(np.mean((y >= p10) & (y <= p90))) if len(y) else 0.8
    return {
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "pinball_loss": pb,
        "coverage_80": cov,
    }


class AdaptationEngine:
    """
    Autonomous closed-loop adaptation controller:
    1. Monitors daily performance & external covariates (ADWIN + Page-Hinkley + PSI/KS)
    2. Trains recency-weighted Covariate Residual Adapter + LightGBM Quantile Challenger
    3. Runs Shadow Champion-Challenger Gate on chronological holdout
    4. Auto-promotes challenger when improvement >= promotion_margin & coverage holds
    5. Auto-rolls back if post-promotion error degrades beyond rollback_threshold
    """

    def __init__(
        self,
        promotion_margin: float = 0.02,
        rollback_threshold: float = 0.05,
        repository: Optional[Any] = None,
        on_model_changed: Optional[Callable[[], None]] = None,
    ):
        self.promotion_margin = promotion_margin
        self.rollback_threshold = rollback_threshold
        self.repository = repository
        self.on_model_changed = on_model_changed
        self.drift_detector = MultiSignalDriftDetector()

    def load_state(self) -> Dict[str, Any]:
        if ADAPTATION_STATE_PATH.exists():
            with open(ADAPTATION_STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "auto_adapt_enabled": True,
            "promotion_margin": self.promotion_margin,
            "rollback_threshold": self.rollback_threshold,
            "last_cycle_at": None,
            "last_decision": "Initialized",
            "post_promotion_baseline_wape": None,
        }

    def save_state(self, state: Dict[str, Any]) -> None:
        ADAPTATION_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(ADAPTATION_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def set_auto_adapt(self, enabled: bool) -> Dict[str, Any]:
        state = self.load_state()
        state["auto_adapt_enabled"] = bool(enabled)
        self.save_state(state)
        return state

    def _load_registry(self) -> Dict[str, Any]:
        if REGISTRY_PATH.exists():
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"active_model": "v2_candidate_lightgbm", "previous_model": "v1_incumbent_lightgbm", "models": {}}

    def _save_registry(self, registry: Dict[str, Any]) -> None:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)
        if self.on_model_changed:
            self.on_model_changed()

    def promote_model(self, version_id: str, reason: str = "Manual promotion") -> Dict[str, Any]:
        registry = self._load_registry()
        models = registry.get("models", {})
        if version_id not in models:
            raise ValueError(f"Model version '{version_id}' is not registered.")

        current_active = registry.get("active_model")
        if current_active and current_active != version_id:
            registry["previous_model"] = current_active
            if current_active in models:
                models[current_active]["status"] = "rollback_available"

        models[version_id]["status"] = "active"
        registry["active_model"] = version_id
        registry["promotion_date"] = datetime.now(timezone.utc).isoformat()
        registry["promotion_reason"] = reason
        self._save_registry(registry)

        if self.repository:
            self.repository.upsert_model_version(
                {
                    "model_id": version_id,
                    "model_family": models[version_id].get("family", "lightgbm"),
                    "artifact_path": models[version_id]["path"],
                    "status": "active",
                    "is_active": True,
                }
            )
        return registry

    def rollback_model(self, reason: str = "Manual rollback") -> Dict[str, Any]:
        registry = self._load_registry()
        prev = registry.get("previous_model")
        curr = registry.get("active_model")
        models = registry.get("models", {})
        if not prev or prev not in models:
            raise ValueError("No previous rollback model is available in registry.")

        if curr and curr in models:
            models[curr]["status"] = "rolled_back"
        models[prev]["status"] = "active"
        registry["active_model"] = prev
        registry["previous_model"] = curr
        registry["promotion_date"] = datetime.now(timezone.utc).isoformat()
        registry["promotion_reason"] = reason
        self._save_registry(registry)

        if self.repository:
            self.repository.log_adaptation_event(
                {
                    "event_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "trigger_type": "Rollback",
                    "trigger_reason": reason,
                    "incumbent_model": curr or "unknown",
                    "candidate_model": prev,
                    "incumbent_wape": 0.0,
                    "candidate_wape": 0.0,
                    "decision": "Rolled Back",
                    "promoted": True,
                    "auto_mode": "Auto" in reason,
                    "details": {"restored_model": prev, "demoted_model": curr},
                }
            )
        return registry

    def check_post_promotion_health(self, recent_wape: float) -> Optional[Dict[str, Any]]:
        state = self.load_state()
        baseline = state.get("post_promotion_baseline_wape")
        if baseline is None or baseline <= 0:
            return None
        if recent_wape > baseline * (1.0 + self.rollback_threshold):
            reg = self.rollback_model(
                reason=f"Auto-rollback: post-promotion WAPE {recent_wape:.2f}% exceeded baseline {baseline:.2f}% by >{self.rollback_threshold*100:.0f}%"
            )
            state["last_decision"] = "Auto-Rolled Back"
            state["post_promotion_baseline_wape"] = None
            self.save_state(state)
            return {"rolled_back": True, "registry": reg}
        return {"rolled_back": False}

    def run_cycle(
        self,
        df: pd.DataFrame,
        daily_metrics_df: pd.DataFrame,
        external_signals: Optional[pd.DataFrame] = None,
        eval_start: str = "2017-08-01",
        eval_end: str = "2017-08-15",
        force_retrain: bool = False,
        max_train_rows: int = 120_000,
    ) -> Dict[str, Any]:
        state = self.load_state()
        eval_start_ts = pd.to_datetime(eval_start)
        eval_end_ts = pd.to_datetime(eval_end)

        # Prepare feature-engineered frame on recent 180-day window for fast local training
        cutoff_history = eval_start_ts - pd.Timedelta(days=180)
        window_df = df[
            (pd.to_datetime(df["date"]) >= cutoff_history)
            & (pd.to_datetime(df["date"]) <= eval_end_ts)
        ].copy()

        fe_df = prepare_training_frame(window_df, external_signals=external_signals)
        base_feat = fe_df[fe_df["date"] < (eval_start_ts - pd.Timedelta(days=15))]
        curr_feat = fe_df[(fe_df["date"] >= (eval_start_ts - pd.Timedelta(days=15))) & (fe_df["date"] < eval_start_ts)]

        drift_report = self.drift_detector.evaluate(
            daily_metrics_df=daily_metrics_df,
            baseline_features_df=base_feat,
            current_features_df=curr_feat,
        )

        if not (drift_report.drift_detected or force_retrain):
            state["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
            state["last_decision"] = "No Drift — Incumbent Retained"
            self.save_state(state)
            return {
                "cycle_executed": False,
                "drift_report": drift_report.to_dict(),
                "decision": state["last_decision"],
            }

        if not state.get("auto_adapt_enabled", True) and not force_retrain:
            state["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
            state["last_decision"] = "Drift Detected — Auto-Adapt Paused"
            self.save_state(state)
            return {
                "cycle_executed": False,
                "drift_report": drift_report.to_dict(),
                "decision": state["last_decision"],
            }

        train_df = fe_df[fe_df["date"] < eval_start_ts].copy()
        eval_df = fe_df[(fe_df["date"] >= eval_start_ts) & (fe_df["date"] <= eval_end_ts)].copy()
        if len(train_df) > max_train_rows:
            train_df = train_df.sort_values("date").tail(max_train_rows).copy()

        # Recency exponential weighting (emphasizes recent market regime)
        days_ago = (eval_start_ts - train_df["date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
        recency_weights = np.exp(-days_ago / 45.0)

        # Incumbent evaluation (baseline: previous active quantile or lag-7/rolling fallback on eval_df)
        registry = self._load_registry()
        incumbent_id = registry.get("active_model", "v2_candidate_lightgbm")

        incumbent_pred_path = PROJECT_ROOT / "models" / "forecasting" / "lgbm_quantile_v3.pkl"
        if incumbent_pred_path.exists():
            incumbent_model = LGBMQuantileForecaster.load(incumbent_pred_path)
            X_eval_inc = eval_df[incumbent_model.feature_names].copy()
            for col in ["store_nbr", "family", "cluster", "type"]:
                X_eval_inc[col] = pd.Categorical(
                    X_eval_inc[col], categories=incumbent_model.categories_map[col]
                )
            inc_q10 = np.maximum(0.0, incumbent_model.models["q10"].predict(X_eval_inc))
            inc_q50 = np.maximum(inc_q10, incumbent_model.models["q50"].predict(X_eval_inc))
            inc_q90 = np.maximum(inc_q50, incumbent_model.models["q90"].predict(X_eval_inc))
        else:
            # Evaluate existing point incumbent or rolling baseline
            inc_q50 = np.maximum(0.0, eval_df["rolling_mean_7"].to_numpy(dtype=float))
            spread = np.maximum(1.0, 0.35 * inc_q50)
            inc_q10 = np.maximum(0.0, inc_q50 - spread)
            inc_q90 = inc_q50 + spread

        y_eval = eval_df["unit_sales"].to_numpy(dtype=float)
        inc_metrics = _compute_metrics(y_eval, inc_q10, inc_q50, inc_q90)

        # Train Challenger LightGBM Quantile Suite on recency-weighted regime
        challenger_id = f"lgbm_quantile_adapted_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        challenger = LGBMQuantileForecaster(model_id=challenger_id)
        challenger.fit(train_df, sample_weight=recency_weights, n_estimators=220, learning_rate=0.06)

        # Split eval_df in half: first half for conformal calibration, second half for unbiased shadow gate
        mid = len(eval_df) // 2
        cal_df = eval_df.iloc[:mid].copy()
        gate_df = eval_df.iloc[mid:].copy()

        def _predict_batch(model_obj: LGBMQuantileForecaster, frame: pd.DataFrame):
            Xf = frame[model_obj.feature_names].copy()
            for col in ["store_nbr", "family", "cluster", "type"]:
                Xf[col] = pd.Categorical(Xf[col], categories=model_obj.categories_map[col])
            p10 = np.maximum(0.0, model_obj.models["q10"].predict(Xf))
            p50 = np.maximum(p10, model_obj.models["q50"].predict(Xf))
            p90 = np.maximum(p50, model_obj.models["q90"].predict(Xf))
            return p10, p50, p90

        cal_q10, cal_q50, cal_q90 = _predict_batch(challenger, cal_df)
        calibrator = ConformalCalibrator(target_coverage=0.80).fit(
            cal_df["unit_sales"].to_numpy(dtype=float), cal_q10, cal_q90
        )

        raw_gate_q10, raw_gate_q50, raw_gate_q90 = _predict_batch(challenger, gate_df)
        gate_q10, gate_q50, gate_q90 = calibrator.calibrate(raw_gate_q10, raw_gate_q50, raw_gate_q90)
        y_gate = gate_df["unit_sales"].to_numpy(dtype=float)

        # Recompute incumbent on exact same gate slice for fair shadow comparison
        inc_gate_metrics = _compute_metrics(y_gate, inc_q10[mid:], inc_q50[mid:], inc_q90[mid:])
        cand_gate_metrics = _compute_metrics(y_gate, gate_q10, gate_q50, gate_q90)

        # Train / update Foundation Covariate Residual Adapter against rolling foundation proxy/residuals
        adapter = CovariateResidualAdapter(adapter_id="foundation_covariate_adapter")
        residuals = train_df["unit_sales"].to_numpy(dtype=float) - train_df["rolling_mean_7"].to_numpy(dtype=float)
        adapter.fit(train_df, residuals, sample_weight=recency_weights)
        adapter_path = adapter.save()

        rel_wape_impr = (
            (inc_gate_metrics["wape"] - cand_gate_metrics["wape"]) / inc_gate_metrics["wape"]
            if inc_gate_metrics["wape"] > 0
            else 0.0
        )
        should_promote = (
            rel_wape_impr >= self.promotion_margin
            and cand_gate_metrics["coverage_80"] >= 0.70
        )

        challenger_rel_path = f"models/registry/{challenger_id}.pkl"
        challenger_abs_path = PROJECT_ROOT / challenger_rel_path
        challenger.save(challenger_abs_path)

        # Save canonical V3 path when promoted
        if should_promote:
            challenger.save(PROJECT_ROOT / "models" / "forecasting" / "lgbm_quantile_v3.pkl")

        cal_path = PROJECT_ROOT / "models" / "adapters" / "conformal_calibrator.json"
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump(calibrator.to_dict(), f, indent=2)

        decision = "Auto-Promoted" if should_promote else "Candidate Retained (Below Promotion Margin)"
        registry.setdefault("models", {})[challenger_id] = {
            "path": challenger_rel_path,
            "family": "lightgbm_quantile",
            "status": "active" if should_promote else "shadow_evaluated",
            "wape": round(cand_gate_metrics["wape"], 4),
            "mae": round(cand_gate_metrics["mae"], 4),
            "pinball_loss": round(cand_gate_metrics["pinball_loss"], 4),
            "coverage_80": round(cand_gate_metrics["coverage_80"], 4),
        }
        registry["conformal_calibrator"] = "models/adapters/conformal_calibrator.json"
        registry["covariate_adapter"] = str(adapter_path.relative_to(PROJECT_ROOT))

        if should_promote:
            if incumbent_id in registry["models"]:
                registry["models"][incumbent_id]["status"] = "rollback_available"
            registry["previous_model"] = incumbent_id
            registry["active_model"] = challenger_id
            registry["promotion_date"] = datetime.now(timezone.utc).isoformat()
            registry["promotion_reason"] = (
                f"Autonomous promotion: {rel_wape_impr*100:.2f}% relative WAPE gain under shadow gate"
            )
            registry["relative_wape_improvement"] = round(rel_wape_impr * 100.0, 2)
            registry["evaluation_period"] = f"{eval_start} to {eval_end}"
            state["post_promotion_baseline_wape"] = round(cand_gate_metrics["wape"], 4)

        self._save_registry(registry)

        state["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
        state["last_decision"] = decision
        self.save_state(state)

        event_payload = {
            "event_date": eval_end,
            "trigger_type": "Drift" if drift_report.drift_detected else "Manual/Scheduled",
            "trigger_reason": drift_report.reason,
            "incumbent_model": incumbent_id,
            "candidate_model": challenger_id,
            "incumbent_wape": round(inc_gate_metrics["wape"], 4),
            "candidate_wape": round(cand_gate_metrics["wape"], 4),
            "incumbent_mae": round(inc_gate_metrics["mae"], 4),
            "candidate_mae": round(cand_gate_metrics["mae"], 4),
            "incumbent_pinball": round(inc_gate_metrics["pinball_loss"], 4),
            "candidate_pinball": round(cand_gate_metrics["pinball_loss"], 4),
            "decision": decision,
            "promoted": should_promote,
            "auto_mode": bool(state.get("auto_adapt_enabled", True)),
            "details": {
                "relative_wape_improvement_pct": round(rel_wape_impr * 100.0, 2),
                "incumbent_coverage_80": round(inc_gate_metrics["coverage_80"], 4),
                "candidate_coverage_80": round(cand_gate_metrics["coverage_80"], 4),
                "conformal_calibrator": calibrator.to_dict(),
                "drift_report": drift_report.to_dict(),
            },
        }
        if self.repository:
            self.repository.log_adaptation_event(event_payload)

        return {
            "cycle_executed": True,
            "drift_report": drift_report.to_dict(),
            "incumbent_metrics": inc_gate_metrics,
            "candidate_metrics": cand_gate_metrics,
            "relative_wape_improvement_pct": round(rel_wape_impr * 100.0, 2),
            "promoted": should_promote,
            "active_model": registry["active_model"],
            "decision": decision,
        }
