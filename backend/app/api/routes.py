"""REST API endpoints for Industrial Digital Twin Predictive Intelligence.

Everything except /api/auth/login requires a JWT bearer token.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import create_token, current_user, verify_password
from app.database.session import get_db
from app.ml.preprocessing import nasa_cmapss, nasa_ims, registry as ds_registry
from app.ml.training import anomaly_trainer, failure_trainer, rul_trainer
from app.models.tables import (AlertRecord, AnomalyRecord, AppSetting, DatasetRecord,
                               FailurePrediction, Machine, MachineHealth,
                               MaintenanceHistory, MaintenanceRecommendation,
                               ModelTrainingHistory, RulPrediction, SensorReading, User, utcnow)
from app.schemas import schemas as s
from app.services import queries as q
from app.services.monitor import monitor

public = APIRouter(prefix="/api")
router = APIRouter(prefix="/api", dependencies=[Depends(current_user)])


def get_machine(db: Session, machine_id: int) -> Machine:
    m = db.get(Machine, machine_id)
    if not m:
        raise HTTPException(404, "Machine not found")
    return m


def filters(machine_id: int | None = None, start: datetime | None = None,
            end: datetime | None = None, limit: int = Query(200, ge=1, le=5000)):
    return dict(machine_id=machine_id, start=start, end=end, limit=limit)


# ---- auth ----------------------------------------------------------------
@public.post("/auth/login", tags=["auth"])
def login(body: s.Login, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == body.username))
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid username or password")
    return {"access_token": create_token(user.username), "username": user.username, "role": user.role}


# ---- dashboard -----------------------------------------------------------
@router.get("/dashboard/summary", tags=["dashboard"])
def summary(db: Session = Depends(get_db)):
    live = monitor.snapshot()["machines"]
    n = len(live) or 1
    count = lambda status: sum(x["health"]["status"] == status for x in live)
    recs = db.scalars(select(MaintenanceRecommendation).where(
        MaintenanceRecommendation.state.in_(q.ACTIVE_STATES)
    ).order_by(MaintenanceRecommendation.created_at.desc()).limit(8)).all()
    alerts = db.scalars(select(AlertRecord).where(
        AlertRecord.resolved.is_(False)
    ).order_by(AlertRecord.created_at.desc()).limit(10)).all()
    datasets = [q.serialize(d) for d in ds_registry.sync_all(db)]
    latest_failure = db.scalar(select(FailurePrediction).order_by(FailurePrediction.id.desc()).limit(1))
    latest_rul = db.scalar(select(RulPrediction).order_by(RulPrediction.id.desc()).limit(1))
    anomalies_count = db.scalar(select(func.count(AnomalyRecord.id)).where(AnomalyRecord.is_anomaly.is_(True))) or 0
    return {
        "total": db.scalar(select(func.count(Machine.id))),
        "healthy": count("Healthy"),
        "warning": count("Warning"),
        "critical": count("Critical"),
        "avg_health": round(sum(x["health"]["score"] for x in live) / n, 1),
        "active_alerts": db.scalar(select(func.count(AlertRecord.id)).where(AlertRecord.resolved.is_(False))) or 0,
        "anomalies_detected": anomalies_count,
        "latest_failure_prediction": q.serialize(latest_failure) if latest_failure else None,
        "latest_rul_prediction": q.serialize(latest_rul) if latest_rul else None,
        "models_status": monitor.models.status(),
        "datasets": datasets,
        "notifications": [q.serialize(r) for r in recs],
        "alerts": [q.serialize(a) for a in alerts],
        "activity": q.history(db, MaintenanceHistory, limit=5),
    }


# ---- machines ------------------------------------------------------------
@router.get("/machines", tags=["machines"])
def list_machines(db: Session = Depends(get_db)):
    return [{**q.serialize(m), "live": monitor.latest.get(m.id)}
            for m in db.scalars(select(Machine).order_by(Machine.id))]


@router.get("/machines/{machine_id}", tags=["machines"])
def get_machine_detail(machine_id: int, db: Session = Depends(get_db)):
    m = get_machine(db, machine_id)
    return {**q.serialize(m), "live": monitor.latest.get(m.id)}


@router.post("/machines", status_code=201, tags=["machines"])
def add_machine(body: s.MachineIn, db: Session = Depends(get_db)):
    if db.scalar(select(Machine.id).where(Machine.code == body.code)):
        raise HTTPException(409, "Machine code already exists")
    if db.scalar(select(func.count(Machine.id))) >= 20:
        raise HTTPException(400, "Limit of 20 virtual machines reached")
    with monitor.lock:
        m = Machine(**body.model_dump(), age_hours=0)
        db.add(m)
        db.flush()
        monitor.register(db, m)
        db.commit()
    return q.serialize(m)


@router.put("/machines/{machine_id}", tags=["machines"])
def edit_machine(machine_id: int, body: s.MachineEdit, db: Session = Depends(get_db)):
    with monitor.lock:
        m = get_machine(db, machine_id)
        m.name, m.location = body.name, body.location
        db.commit()
    return q.serialize(m)


@router.delete("/machines/{machine_id}", status_code=204, tags=["machines"])
def delete_machine(machine_id: int, db: Session = Depends(get_db)):
    with monitor.lock:
        db.delete(get_machine(db, machine_id))
        db.commit()
        monitor.remove(machine_id)


# ---- datasets ------------------------------------------------------------
@router.get("/datasets", tags=["datasets"])
def list_datasets(db: Session = Depends(get_db)):
    return [q.serialize(d) for d in ds_registry.sync_all(db)]


@router.get("/datasets/{dataset_id}/info", tags=["datasets"])
def dataset_info(dataset_id: str, db: Session = Depends(get_db)):
    rec = ds_registry.get_by_id_or_key(db, dataset_id)
    if not rec:
        raise HTTPException(404, "Dataset not found")
    return q.serialize(ds_registry.sync_dataset(db, rec.dataset_key))


@router.post("/datasets/{dataset_id}/validate", tags=["datasets"])
def validate_dataset(dataset_id: str, db: Session = Depends(get_db)):
    rec = ds_registry.get_by_id_or_key(db, dataset_id)
    if not rec:
        raise HTTPException(404, "Dataset not found")
    return q.serialize(ds_registry.sync_dataset(db, rec.dataset_key))


@router.get("/datasets/{dataset_id}/preview", tags=["datasets"])
def preview_dataset(dataset_id: str, limit: int = Query(25, ge=1, le=200), db: Session = Depends(get_db)):
    rec = ds_registry.get_by_id_or_key(db, dataset_id)
    if not rec:
        raise HTTPException(404, "Dataset not found")
    try:
        return ds_registry.preview_dataset(rec.dataset_key, limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.post("/datasets/upload", tags=["datasets"])
def upload_dataset(
    dataset_key: str = Form(...),
    subfolder: str | None = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    try:
        rec = ds_registry.save_uploaded_file(db, dataset_key, file, subfolder=subfolder)
        return q.serialize(rec)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.post("/datasets/{dataset_id}/preprocess", tags=["datasets"])
def preprocess_dataset(
    dataset_id: str,
    subset: str = "FD001",
    test_set: str | None = None,
    max_files: int | None = None,
    rul_cap: int = 125,
    db: Session = Depends(get_db),
):
    rec = ds_registry.get_by_id_or_key(db, dataset_id)
    if not rec:
        raise HTTPException(404, "Dataset not found")
    try:
        updated, meta = ds_registry.preprocess_dataset(
            db, rec.dataset_key, subset=subset, test_set=test_set, max_files=max_files, rul_cap=rul_cap
        )
        return {"dataset": q.serialize(updated), "preprocessing": meta}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Preprocessing failed: {exc}")


# ---- model training ------------------------------------------------------
def _record_training(db: Session, task_key: str, dataset_key: str, model_name: str, params: dict, fn):
    rec = db.scalar(select(DatasetRecord).where(DatasetRecord.dataset_key == dataset_key))
    run = ModelTrainingHistory(
        task_key=task_key, model_name=model_name, dataset_key=dataset_key,
        status="running", params_json=params, started_at=utcnow(),
    )
    db.add(run)
    if rec:
        rec.training_status = "running"
    db.commit()
    try:
        result = fn()
        run.status = "completed"
        run.selected = True
        run.model_name = result.get("selected_model") or result.get("model_name") or model_name
        run.dataset_source = result.get("dataset_source")
        run.metrics_json = result
        run.completed_at = utcnow()
        if rec:
            rec.training_status = "trained"
            rec.last_error = None
        db.commit()
        monitor.models.reload()
        return {"run": q.serialize(run), "metrics": result}
    except Exception as exc:
        run.status = "failed"
        run.error_message = str(exc)
        run.completed_at = utcnow()
        if rec:
            rec.training_status = "failed"
            rec.last_error = str(exc)
        db.commit()
        raise HTTPException(400, str(exc))


@router.post("/models/train/failure", tags=["models"])
def train_failure(body: s.TrainFailureIn = s.TrainFailureIn(), db: Session = Depends(get_db)):
    return _record_training(
        db, "failure", "AI4I", "RandomForest+XGBoost", body.model_dump(),
        lambda: failure_trainer.train_failure_models(body.test_size, body.random_state),
    )


@router.post("/models/train/anomaly", tags=["models"])
def train_anomaly(body: s.TrainAnomalyIn = s.TrainAnomalyIn(), db: Session = Depends(get_db)):
    return _record_training(
        db, "anomaly", "NASA_IMS", "IsolationForest", body.model_dump(),
        lambda: anomaly_trainer.train_anomaly_model(
            body.contamination, body.healthy_fraction, body.max_files, body.random_state
        ),
    )


@router.post("/models/train/rul", tags=["models"])
def train_rul(body: s.TrainRulIn = s.TrainRulIn(), db: Session = Depends(get_db)):
    return _record_training(
        db, "rul", "NASA_CMAPSS", "LSTM", body.model_dump(),
        lambda: rul_trainer.train_rul_model(
            body.subset, body.sequence_length, body.rul_cap, body.epochs, body.batch_size, body.random_state
        ),
    )


@router.get("/models/status", tags=["models"])
def model_status():
    return monitor.models.status()


@router.get("/models/metrics", tags=["models"])
def model_metrics():
    return monitor.models.all_metrics()


@router.get("/models/history", tags=["models"])
def training_history(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)):
    return q.history(db, ModelTrainingHistory, limit=limit)


# ---- sensors & simulation ------------------------------------------------
def sim_state():
    return {
        "running": monitor.running,
        "interval_seconds": monitor.interval,
        "hours_per_tick": monitor.hours_per_tick,
        "data_source": "simulated",
    }


@router.get("/sensors/live", tags=["sensors"])
def live():
    return monitor.snapshot()


@router.get("/sensors/history", tags=["sensors"])
def sensor_history(f: dict = Depends(filters), db: Session = Depends(get_db)):
    return q.history(db, SensorReading, **f)


@router.get("/simulation", tags=["simulation"])
def simulation_status():
    return sim_state()


@router.post("/simulation/start", tags=["simulation"])
def start(body: s.SimulationIn | None = None):
    if body and body.interval_seconds:
        monitor.interval = body.interval_seconds
    if body and body.hours_per_tick:
        monitor.hours_per_tick = body.hours_per_tick
    monitor.running = True
    return sim_state()


@router.post("/simulation/stop", tags=["simulation"])
def stop():
    monitor.running = False
    return sim_state()


@router.post("/simulation/reset", tags=["simulation"])
def reset():
    monitor.reset()
    return sim_state()


# ---- failure prediction (AI4I) -------------------------------------------
@router.post("/predictions/failure", tags=["predictions"])
def predict_failure(body: s.AI4IFeaturesIn, db: Session = Depends(get_db)):
    r = monitor.config["risk"]
    try:
        out = monitor.models.predict_failure(body.model_dump(), r["warning"], r["critical"])
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    row = FailurePrediction(
        machine_id=body.machine_id,
        machine_label=body.machine_label,
        probability=out["probability"],
        condition=out["condition"],
        risk=out["risk"],
        confidence=out["confidence"],
        model_name=out["model_name"],
        dataset_source=out["dataset_source"],
        data_source="real_model_inference",
        input_json=out["input_features"],
    )
    db.add(row)
    if out["risk"] in ("Warning", "Critical"):
        db.add(AlertRecord(
            machine_id=body.machine_id, machine_label=body.machine_label,
            category="Failure Risk", severity=out["risk"],
            issue=f"Predicted failure probability {out['probability']:.1%} ({out['model_name']})",
            action="Inspect machine immediately and verify AI4I operating parameters",
            dedup_key=f"ai4i_{body.machine_label}",
        ))
    db.commit()
    return {**out, "id": row.id, "timestamp": row.created_at.isoformat() + "Z"}


@router.get("/predictions/history", tags=["predictions"])
def failure_history(f: dict = Depends(filters), db: Session = Depends(get_db)):
    return q.history(db, FailurePrediction, **f)


# ---- anomaly detection (NASA IMS) ----------------------------------------
@router.get("/anomaly/features", tags=["anomaly"])
def anomaly_features_info():
    feat_path = nasa_ims.PROCESSED_DIR / "ims_features.csv"
    if not feat_path.exists():
        return {"available": False, "count": 0, "features": []}
    df = pd.read_csv(feat_path, nrows=1)
    full_count = sum(1 for _ in feat_path.open("r", encoding="utf-8")) - 1
    cols = [c for c in df.columns if c not in {"file_index", "file_name"}]
    return {"available": True, "count": max(0, full_count), "features": cols}


@router.post("/anomaly/detect", tags=["anomaly"])
def detect_anomaly(body: s.IMSFeaturesIn, db: Session = Depends(get_db)):
    try:
        out = monitor.models.detect_anomaly(features=body.features, sample_index=body.sample_index)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except (ValueError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc))

    row = AnomalyRecord(
        machine_id=body.machine_id,
        machine_label=body.machine_label,
        score=out["score"],
        is_anomaly=out["is_anomaly"],
        parameter=out["parameter"],
        action=out["action"],
        model_name=out["model_name"],
        dataset_source=out["dataset_source"],
        data_source="real_model_inference",
        feature_values_json=out["feature_values"],
    )
    db.add(row)
    if out["is_anomaly"]:
        db.add(AlertRecord(
            machine_id=body.machine_id, machine_label=body.machine_label,
            category="Bearing Anomaly", severity="Warning",
            issue=f"Abnormal vibration pattern on {out['parameter']} (score {out['score']:.3f})",
            action="Inspect bearing and review vibration trend (anomaly requires investigation)",
            dedup_key=f"ims_{body.machine_label}_{out['parameter']}",
        ))
    db.commit()
    return {**out, "id": row.id, "timestamp": row.created_at.isoformat() + "Z"}


@router.get("/anomaly/history", tags=["anomaly"])
def anomaly_history(f: dict = Depends(filters), db: Session = Depends(get_db)):
    return q.history(db, AnomalyRecord, **f)


# ---- RUL prediction (NASA C-MAPSS) ---------------------------------------
@router.get("/rul/units", tags=["rul"])
def rul_units():
    cfg_path = monitor.models.rul_config
    if not cfg_path:
        return {"available": False, "subset": None, "units": []}
    subset = cfg_path["subset"]
    test_path = nasa_cmapss.PROCESSED_DIR / f"test_{subset}_clean.csv"
    if not test_path.exists():
        return {"available": False, "subset": subset, "units": []}
    df = pd.read_csv(test_path, usecols=["unit_number"])
    units = sorted(int(u) for u in df["unit_number"].unique().tolist())
    return {"available": True, "subset": subset, "sequence_length": cfg_path["sequence_length"], "units": units}


@router.post("/rul/predict", tags=["rul"])
def predict_rul(body: s.CMAPSSRulIn, db: Session = Depends(get_db)):
    try:
        out = monitor.models.predict_rul(subset=body.subset, unit_number=body.unit_number, sequence=body.sequence)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc))

    row = RulPrediction(
        machine_id=body.machine_id,
        engine_id=body.engine_id if body.unit_number is None else f"{body.subset}-Unit-{body.unit_number}",
        rul_value=out["rul_value"],
        rul_unit=out["rul_unit"],
        capped=out["capped"],
        trend=out["trend"],
        model_name=out["model_name"],
        dataset_source=out["dataset_source"],
        data_source="real_model_inference",
    )
    db.add(row)
    if out["rul_value"] <= 25:
        db.add(AlertRecord(
            machine_id=body.machine_id, machine_label=row.engine_id or body.engine_id,
            category="Low Remaining Useful Life", severity="Critical",
            issue=f"Estimated RUL {out['rul_value']} cycles ({out['dataset_source']})",
            action="Schedule engine/component inspection and replacement planning",
            dedup_key=f"rul_{row.engine_id}",
        ))
    db.commit()
    return {**out, "id": row.id, "engine_id": row.engine_id, "timestamp": row.created_at.isoformat() + "Z"}


@router.get("/rul/history", tags=["rul"])
def rul_history(f: dict = Depends(filters), db: Session = Depends(get_db)):
    return q.history(db, RulPrediction, **f)


# ---- health & maintenance ------------------------------------------------
@router.get("/health/{machine_id}", tags=["health"])
def health(machine_id: int, db: Session = Depends(get_db)):
    get_machine(db, machine_id)
    return {
        "latest": monitor.latest.get(machine_id),
        "config": monitor.config,
        "history": q.history(db, MachineHealth, machine_id=machine_id, limit=100),
    }


@router.get("/maintenance/recommendations", tags=["maintenance"])
def recommendations(machine_id: int | None = None, db: Session = Depends(get_db)):
    query = select(MaintenanceRecommendation).where(MaintenanceRecommendation.state.in_(q.ACTIVE_STATES))
    if machine_id:
        query = query.where(MaintenanceRecommendation.machine_id == machine_id)
    rows = db.scalars(query.order_by(MaintenanceRecommendation.priority, MaintenanceRecommendation.id.desc()))
    return [q.serialize(r) for r in rows]


@router.post("/maintenance/{machine_id}/complete", tags=["maintenance"])
def complete(machine_id: int, user: str = Depends(current_user), db: Session = Depends(get_db)):
    with monitor.lock:
        m = get_machine(db, machine_id)
        recs = db.scalars(select(MaintenanceRecommendation).where(
            MaintenanceRecommendation.machine_id == machine_id,
            MaintenanceRecommendation.state.in_(q.ACTIVE_STATES),
        )).all()
        actions = "; ".join(r.action for r in recs) or "Routine service"
        for r in recs:
            r.state = "completed"
        for a in db.scalars(select(AlertRecord).where(
            AlertRecord.machine_id == machine_id, AlertRecord.resolved.is_(False)
        )):
            a.resolved = True
        db.add(MaintenanceHistory(
            machine_id=machine_id, performed_by=user,
            recommendation_id=recs[0].id if recs else None,
            description=actions[:300],
        ))
        monitor.service_machine(db, m)
        db.commit()
    return {"ok": True}


# ---- alerts --------------------------------------------------------------
@router.get("/alerts", tags=["alerts"])
def list_alerts(
    include_resolved: bool = False,
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    stmt = select(AlertRecord)
    if not include_resolved:
        stmt = stmt.where(AlertRecord.resolved.is_(False))
    rows = db.scalars(stmt.order_by(AlertRecord.created_at.desc(), AlertRecord.id.desc()).limit(limit))
    return [q.serialize(r) for r in rows]


@router.put("/alerts/{alert_id}/acknowledge", tags=["alerts"])
def acknowledge_alert(alert_id: int, user: str = Depends(current_user), db: Session = Depends(get_db)):
    alert = db.get(AlertRecord, alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    alert.acknowledged = True
    alert.acknowledged_by = user
    alert.acknowledged_at = utcnow()
    db.commit()
    return q.serialize(alert)


# ---- history export & reports --------------------------------------------
DatasetExport = Literal["sensors", "failure", "anomaly", "rul", "health", "maintenance", "recommendations", "alerts", "training"]


def download(content, media, filename):
    return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/history/{dataset}", tags=["analytics"])
def dataset_history(dataset: DatasetExport, f: dict = Depends(filters),
                    format: Literal["json", "csv"] = "json", db: Session = Depends(get_db)):
    rows = q.history(db, q.DATASETS[dataset], **f)
    return download(q.to_csv(rows), "text/csv", f"{dataset}.csv") if format == "csv" else rows


@router.get("/reports", tags=["reports"])
def reports(machine_id: int, start: datetime | None = None, end: datetime | None = None,
            format: Literal["json", "csv", "pdf"] = "json", db: Session = Depends(get_db)):
    m = get_machine(db, machine_id)
    data = q.report(db, m, start, end)
    if format == "csv":
        return download(q.to_csv(q.report_rows(data)), "text/csv", f"report-{m.code}.csv")
    if format == "pdf":
        return download(q.report_pdf(data), "application/pdf", f"report-{m.code}.pdf")
    return data


@router.get("/reports/pdf", tags=["reports"])
def reports_pdf(machine_id: int, start: datetime | None = None, end: datetime | None = None,
                db: Session = Depends(get_db)):
    m = get_machine(db, machine_id)
    data = q.report(db, m, start, end)
    return download(q.report_pdf(data), "application/pdf", f"report-{m.code}.pdf")


@router.get("/reports/csv", tags=["reports"])
def reports_csv(machine_id: int, start: datetime | None = None, end: datetime | None = None,
                db: Session = Depends(get_db)):
    m = get_machine(db, machine_id)
    data = q.report(db, m, start, end)
    return download(q.to_csv(q.report_rows(data)), "text/csv", f"report-{m.code}.csv")


# ---- settings ------------------------------------------------------------
@router.get("/settings", tags=["settings"])
def get_app_settings():
    return {"interval": monitor.interval, "hours_per_tick": monitor.hours_per_tick, "health": monitor.config}


@router.put("/settings", tags=["settings"])
def put_app_settings(body: s.SettingsIn, db: Session = Depends(get_db)):
    value = body.model_dump()
    with monitor.lock:
        monitor.interval, monitor.hours_per_tick = body.interval, body.hours_per_tick
        monitor.config = value["health"]
        db.merge(AppSetting(key="config", value=value))
        db.commit()
    return value
