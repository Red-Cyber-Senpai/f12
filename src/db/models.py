from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class SeriesCatalog(Base):
    __tablename__ = "series_catalog"
    __table_args__ = (UniqueConstraint("store_nbr", "family", name="uq_store_family"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    store_nbr: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    family: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    city: Mapped[str] = mapped_column(String(80), nullable=False)
    state: Mapped[str] = mapped_column(String(80), nullable=False)
    cluster: Mapped[int] = mapped_column(Integer, nullable=False)
    store_type: Mapped[str] = mapped_column(String(16), nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    active_90d: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_sale_date: Mapped[str] = mapped_column(String(16), nullable=False)


class ForecastRecord(Base):
    __tablename__ = "forecast_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    store_nbr: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    family: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    forecast_date: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    horizon_step: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    model_id: Mapped[str] = mapped_column(String(80), nullable=False)
    point_forecast: Mapped[float] = mapped_column(Float, nullable=False)
    q10: Mapped[float] = mapped_column(Float, nullable=False)
    q50: Mapped[float] = mapped_column(Float, nullable=False)
    q90: Mapped[float] = mapped_column(Float, nullable=False)
    onpromotion: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MonitoringMetric(Base):
    __tablename__ = "monitoring_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    wape: Mapped[float] = mapped_column(Float, nullable=False)
    pinball_loss: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    coverage_80: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    mean_error: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    drift_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    drift_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AdaptationEvent(Base):
    __tablename__ = "adaptation_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_date: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    trigger_type: Mapped[str] = mapped_column(String(64), nullable=False)
    trigger_reason: Mapped[str] = mapped_column(Text, nullable=False)
    incumbent_model: Mapped[str] = mapped_column(String(80), nullable=False)
    candidate_model: Mapped[str] = mapped_column(String(80), nullable=False)
    incumbent_wape: Mapped[float] = mapped_column(Float, nullable=False)
    candidate_wape: Mapped[float] = mapped_column(Float, nullable=False)
    incumbent_mae: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    candidate_mae: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    incumbent_pinball: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    candidate_pinball: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    decision: Mapped[str] = mapped_column(String(64), nullable=False)
    promoted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    auto_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    model_family: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    wape: Mapped[float] = mapped_column(Float, nullable=True)
    mae: Mapped[float] = mapped_column(Float, nullable=True)
    pinball_loss: Mapped[float] = mapped_column(Float, nullable=True)
    coverage_80: Mapped[float] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
