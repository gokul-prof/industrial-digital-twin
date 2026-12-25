"""SQLAlchemy ORM models. All timestamps are stored as naive UTC."""
from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(24), default="admin")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Machine(Base):
    __tablename__ = "machines"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(100))
    profile: Mapped[str] = mapped_column(String(32))
    location: Mapped[str] = mapped_column(String(100), default="Plant A")
    # Simulator state, so degradation survives a backend restart.
    age_hours: Mapped[float] = mapped_column(Float, default=0)
    life_hours: Mapped[float] = mapped_column(Float, default=800)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    readings = relationship("SensorReading", cascade="all, delete-orphan", passive_deletes=True)


class DatasetRecord(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_key: Mapped[str] = mapped_column(String(32), unique=True, index=True)  # AI4I | NASA_IMS | NASA_CMAPSS
    name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(80))
    folder_path: Mapped[str] = mapped_column(String(255))
    file_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    file_format: Mapped[str | None] = mapped_column(String(40), nullable=True)
    available: Mapped[bool] = mapped_column(Boolean, default=False)
    record_count: Mapped[int] = mapped_column(Integer, default=0)
    column_count: Mapped[int] = mapped_column(Integer, default=0)
    columns_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    missing_count: Mapped[int] = mapped_column(Integer, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, default=0)
    validation_status: Mapped[str] = mapped_column(String(32), default="missing")  # missing | valid | invalid
    preprocessing_status: Mapped[str] = mapped_column(String(32), default="pending")  # pending | running | ready | failed
    training_status: Mapped[str] = mapped_column(String(32), default="not_trained")  # not_trained | running | trained | failed
    summary_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ModelTrainingHistory(Base):
    __tablename__ = "model_training_history"
    id: Mapped[int] = mapped_column(primary_key=True)
    task_key: Mapped[str] = mapped_column(String(32), index=True)  # failure | anomaly | rul
    model_name: Mapped[str] = mapped_column(String(80))
    dataset_key: Mapped[str] = mapped_column(String(32), index=True)
    dataset_source: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(24), index=True)  # running | completed | failed
    selected: Mapped[bool] = mapped_column(Boolean, default=False)
    metrics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    params_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class MachineRecord:
    """Columns shared by every per-machine time-series table."""
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


def time_index(table: str):
    return (Index(f"ix_{table}_machine_time", "machine_id", "created_at"),)


class SensorReading(MachineRecord, Base):
    __tablename__ = "sensor_readings"
    __table_args__ = time_index("sensor_readings")
    temperature: Mapped[float] = mapped_column(Float)
    vibration: Mapped[float] = mapped_column(Float)
    pressure: Mapped[float] = mapped_column(Float)
    rpm: Mapped[float] = mapped_column(Float)
    load: Mapped[float] = mapped_column(Float)
    mode: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="Running")
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True)
    data_source: Mapped[str] = mapped_column(String(40), default="simulated")


class FailurePrediction(Base):
    __tablename__ = "failure_predictions"
    __table_args__ = (Index("ix_failure_predictions_machine_time", "machine_id", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"), nullable=True)
    machine_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    probability: Mapped[float] = mapped_column(Float)
    condition: Mapped[str] = mapped_column(String(40))
    risk: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(64))
    dataset_source: Mapped[str] = mapped_column(String(80), default="AI4I 2020")
    data_source: Mapped[str] = mapped_column(String(40), default="real_model_inference")
    input_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class AnomalyRecord(Base):
    __tablename__ = "anomaly_records"
    __table_args__ = (Index("ix_anomaly_records_machine_time", "machine_id", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"), nullable=True)
    machine_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    score: Mapped[float] = mapped_column(Float)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, index=True)
    parameter: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(240))
    model_name: Mapped[str] = mapped_column(String(64), default="IsolationForest")
    dataset_source: Mapped[str] = mapped_column(String(80), default="NASA IMS")
    data_source: Mapped[str] = mapped_column(String(40), default="real_model_inference")
    feature_values_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class RulPrediction(Base):
    __tablename__ = "rul_predictions"
    __table_args__ = (Index("ix_rul_predictions_machine_time", "machine_id", "created_at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"), nullable=True)
    engine_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rul_value: Mapped[float] = mapped_column(Float)
    rul_unit: Mapped[str] = mapped_column(String(24), default="cycles")
    capped: Mapped[bool] = mapped_column(Boolean, default=False)
    trend: Mapped[str | None] = mapped_column(String(40), nullable=True)
    model_name: Mapped[str] = mapped_column(String(64), default="LSTM")
    dataset_source: Mapped[str] = mapped_column(String(80), default="NASA C-MAPSS")
    data_source: Mapped[str] = mapped_column(String(40), default="real_model_inference")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class MachineHealth(MachineRecord, Base):
    __tablename__ = "machine_health"
    __table_args__ = time_index("machine_health")
    score: Mapped[float] = mapped_column(Float)
    category: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))
    components: Mapped[dict] = mapped_column(JSON)
    sensor_status: Mapped[dict] = mapped_column(JSON)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    data_source: Mapped[str] = mapped_column(String(40), default="simulated")


class MaintenanceRecommendation(MachineRecord, Base):
    __tablename__ = "maintenance_recommendations"
    __table_args__ = time_index("maintenance_recommendations")
    rule_key: Mapped[str] = mapped_column(String(48))
    issue: Mapped[str] = mapped_column(String(200))
    risk: Mapped[str] = mapped_column(String(20))
    action: Mapped[str] = mapped_column(String(240))
    priority: Mapped[str] = mapped_column(String(20))
    timeframe: Mapped[str] = mapped_column(String(60))
    state: Mapped[str] = mapped_column(String(20), default="open", index=True)


class MaintenanceHistory(MachineRecord, Base):
    __tablename__ = "maintenance_history"
    __table_args__ = time_index("maintenance_history")
    recommendation_id: Mapped[int | None] = mapped_column(
        ForeignKey("maintenance_recommendations.id", ondelete="SET NULL"), nullable=True)
    description: Mapped[str] = mapped_column(String(300))
    performed_by: Mapped[str] = mapped_column(String(64))


class AlertRecord(Base):
    __tablename__ = "alerts"
    __table_args__ = (Index("ix_alerts_machine_active", "machine_id", "resolved", "dedup_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"), nullable=True)
    machine_label: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(20), index=True)  # Warning | Critical
    issue: Mapped[str] = mapped_column(String(240))
    action: Mapped[str] = mapped_column(String(240))
    dedup_key: Mapped[str] = mapped_column(String(80), index=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    acknowledged_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class AppSetting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)
