import json
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.db.config import init_db, SessionLocal
from src.db.models import (
    AdaptationEvent,
    ForecastRecord,
    ModelVersion,
    MonitoringMetric,
    SeriesCatalog,
)


class F12Repository:
    """Persistence facade supporting PostgreSQL and local SQLite seamlessly."""

    def __init__(self, session_factory=SessionLocal):
        self.session_factory = session_factory
        init_db()

    def upsert_series_catalog(self, records: List[Dict[str, Any]]) -> int:
        with self.session_factory() as db:
            existing = {
                (row.store_nbr, row.family): row
                for row in db.scalars(select(SeriesCatalog)).all()
            }
            for rec in records:
                key = (int(rec["store_nbr"]), str(rec["family"]))
                if key in existing:
                    obj = existing[key]
                    obj.city = str(rec["city"])
                    obj.state = str(rec["state"])
                    obj.cluster = int(rec["cluster"])
                    obj.store_type = str(rec["store_type"])
                    obj.total_rows = int(rec["total_rows"])
                    obj.active_90d = bool(rec["active_90d"])
                    obj.last_sale_date = str(rec["last_sale_date"])
                else:
                    db.add(
                        SeriesCatalog(
                            store_nbr=key[0],
                            family=key[1],
                            city=str(rec["city"]),
                            state=str(rec["state"]),
                            cluster=int(rec["cluster"]),
                            store_type=str(rec["store_type"]),
                            total_rows=int(rec["total_rows"]),
                            active_90d=bool(rec["active_90d"]),
                            last_sale_date=str(rec["last_sale_date"]),
                        )
                    )
            db.commit()
            return len(records)

    def get_catalog(self) -> List[Dict[str, Any]]:
        with self.session_factory() as db:
            rows = db.scalars(
                select(SeriesCatalog).order_by(
                    SeriesCatalog.store_nbr, SeriesCatalog.family
                )
            ).all()
            return [
                {
                    "store_nbr": r.store_nbr,
                    "family": r.family,
                    "city": r.city,
                    "state": r.state,
                    "cluster": r.cluster,
                    "store_type": r.store_type,
                    "total_rows": r.total_rows,
                    "active_90d": r.active_90d,
                    "last_sale_date": r.last_sale_date,
                }
                for r in rows
            ]

    def log_forecast(self, records: List[Dict[str, Any]]) -> None:
        with self.session_factory() as db:
            for rec in records:
                db.add(ForecastRecord(**rec))
            db.commit()

    def log_monitoring_metric(self, metric: Dict[str, Any]) -> None:
        with self.session_factory() as db:
            db.add(MonitoringMetric(**metric))
            db.commit()

    def get_monitoring_metrics(self, limit: int = 120) -> List[Dict[str, Any]]:
        with self.session_factory() as db:
            rows = db.scalars(
                select(MonitoringMetric).order_by(MonitoringMetric.date).limit(limit)
            ).all()
            return [
                {
                    "date": r.date,
                    "model_id": r.model_id,
                    "mae": r.mae,
                    "rmse": r.rmse,
                    "wape": r.wape,
                    "pinball_loss": r.pinball_loss,
                    "coverage_80": r.coverage_80,
                    "mean_error": r.mean_error,
                    "observations": r.observations,
                    "drift_score": r.drift_score,
                    "drift_detected": r.drift_detected,
                }
                for r in rows
            ]

    def log_adaptation_event(self, event: Dict[str, Any]) -> None:
        payload = dict(event)
        if "details" in payload and "details_json" not in payload:
            payload["details_json"] = json.dumps(payload.pop("details"))
        with self.session_factory() as db:
            db.add(AdaptationEvent(**payload))
            db.commit()

    def get_adaptation_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.session_factory() as db:
            rows = db.scalars(
                select(AdaptationEvent)
                .order_by(desc(AdaptationEvent.id))
                .limit(limit)
            ).all()
            return [
                {
                    "id": r.id,
                    "event_date": r.event_date,
                    "trigger_type": r.trigger_type,
                    "trigger_reason": r.trigger_reason,
                    "incumbent_model": r.incumbent_model,
                    "candidate_model": r.candidate_model,
                    "incumbent_wape": r.incumbent_wape,
                    "candidate_wape": r.candidate_wape,
                    "incumbent_mae": r.incumbent_mae,
                    "candidate_mae": r.candidate_mae,
                    "incumbent_pinball": r.incumbent_pinball,
                    "candidate_pinball": r.candidate_pinball,
                    "decision": r.decision,
                    "promoted": r.promoted,
                    "auto_mode": r.auto_mode,
                    "details": json.loads(r.details_json or "{}"),
                }
                for r in rows
            ]

    def upsert_model_version(self, model_info: Dict[str, Any]) -> None:
        with self.session_factory() as db:
            if model_info.get("is_active"):
                for mv in db.scalars(select(ModelVersion)).all():
                    mv.is_active = False
            existing = db.scalar(
                select(ModelVersion).where(
                    ModelVersion.model_id == model_info["model_id"]
                )
            )
            if existing:
                for k, v in model_info.items():
                    setattr(existing, k, v)
            else:
                db.add(ModelVersion(**model_info))
            db.commit()
