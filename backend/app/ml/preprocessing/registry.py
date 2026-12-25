"""Unified dataset registry service for validation, upload, preview, and preprocessing."""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR
from app.ml.preprocessing import ai4i, nasa_cmapss, nasa_ims
from app.models.tables import DatasetRecord, utcnow

DATASET_KEYS = ("AI4I", "NASA_IMS", "NASA_CMAPSS")

INSPECTORS = {
    "AI4I": ai4i.inspect_ai4i,
    "NASA_IMS": nasa_ims.inspect_ims,
    "NASA_CMAPSS": nasa_cmapss.inspect_cmapss,
}

PREVIEWERS = {
    "AI4I": ai4i.preview_ai4i,
    "NASA_IMS": nasa_ims.preview_ims,
    "NASA_CMAPSS": nasa_cmapss.preview_cmapss,
}

FOLDERS = {
    "AI4I": ai4i.DATASET_DIR,
    "NASA_IMS": nasa_ims.DATASET_DIR,
    "NASA_CMAPSS": nasa_cmapss.DATASET_DIR,
}

META = {
    "AI4I": ("UCI AI4I 2020 Predictive Maintenance", "Machine Failure Prediction"),
    "NASA_IMS": ("NASA IMS Bearing Dataset", "Bearing Vibration & Anomaly Detection"),
    "NASA_CMAPSS": ("NASA C-MAPSS Turbofan Dataset", "Remaining Useful Life (RUL)"),
}


def ensure_records(db: Session) -> dict[str, DatasetRecord]:
    records = {r.dataset_key: r for r in db.scalars(select(DatasetRecord))}
    changed = False
    for key in DATASET_KEYS:
        if key not in records:
            name, category = META[key]
            rec = DatasetRecord(dataset_key=key, name=name, category=category, folder_path=str(FOLDERS[key]))
            db.add(rec)
            records[key] = rec
            changed = True
    if changed:
        db.commit()
    return records


def sync_dataset(db: Session, dataset_key: str) -> DatasetRecord:
    if dataset_key not in INSPECTORS:
        raise ValueError(f"Unknown dataset key: {dataset_key}")
    records = ensure_records(db)
    rec = records[dataset_key]
    info = INSPECTORS[dataset_key]()
    rec.available = info["available"]
    rec.validation_status = info["validation_status"]
    rec.file_name = info["file_name"]
    rec.file_format = info["file_format"]
    rec.record_count = info["record_count"]
    rec.column_count = info["column_count"]
    rec.columns_json = info["columns"]
    rec.missing_count = info["missing_count"]
    rec.duplicate_count = info["duplicate_count"]
    rec.summary_json = info["summary"]
    rec.last_error = info["error"]
    if not info["available"]:
        rec.preprocessing_status = "pending"
    elif (FOLDERS[dataset_key] / "_processed").exists():
        # Check if processed metadata already exists
        if any((FOLDERS[dataset_key] / "_processed").glob("metadata*.json")):
            rec.preprocessing_status = "ready"
    rec.updated_at = utcnow()
    db.commit()
    db.refresh(rec)
    return rec


def sync_all(db: Session) -> list[DatasetRecord]:
    return [sync_dataset(db, k) for k in DATASET_KEYS]


def get_by_id_or_key(db: Session, identifier: str) -> DatasetRecord | None:
    if identifier.isdigit():
        return db.get(DatasetRecord, int(identifier))
    return db.scalar(select(DatasetRecord).where(DatasetRecord.dataset_key == identifier.upper()))


def save_uploaded_file(db: Session, dataset_key: str, upload: UploadFile, subfolder: str | None = None) -> DatasetRecord:
    key = dataset_key.upper()
    if key not in FOLDERS:
        raise ValueError(f"Invalid dataset_key '{dataset_key}'. Must be one of {DATASET_KEYS}.")
    if not upload.filename:
        raise ValueError("Uploaded file must have a filename.")

    # Prevent path traversal by stripping directory parts.
    safe_name = Path(upload.filename).name
    if not safe_name or safe_name.startswith("."):
        raise ValueError("Invalid filename.")

    target_dir = FOLDERS[key]
    if subfolder:
        safe_sub = Path(subfolder).name
        if safe_sub and not safe_sub.startswith(".") and safe_sub != "_processed":
            target_dir = target_dir / safe_sub
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / safe_name

    with dest.open("wb") as out:
        shutil.copyfileobj(upload.file, out)

    return sync_dataset(db, key)


def preview_dataset(dataset_key: str, limit: int = 25) -> dict:
    if dataset_key not in PREVIEWERS:
        raise ValueError(f"Unknown dataset key: {dataset_key}")
    return PREVIEWERS[dataset_key](limit=limit)


def preprocess_dataset(db: Session, dataset_key: str, **kwargs) -> tuple[DatasetRecord, dict]:
    records = ensure_records(db)
    rec = records[dataset_key]
    rec.preprocessing_status = "running"
    rec.last_error = None
    db.commit()
    try:
        if dataset_key == "AI4I":
            meta = ai4i.preprocess_ai4i()
        elif dataset_key == "NASA_IMS":
            meta = nasa_ims.preprocess_ims(
                test_set=kwargs.get("test_set"),
                max_files=kwargs.get("max_files"),
            )
        elif dataset_key == "NASA_CMAPSS":
            meta = nasa_cmapss.preprocess_cmapss(
                subset=kwargs.get("subset", "FD001"),
                rul_cap=kwargs.get("rul_cap", 125),
            )
        else:
            raise ValueError(f"Unknown dataset key: {dataset_key}")
        rec = sync_dataset(db, dataset_key)
        rec.preprocessing_status = "ready"
        rec.summary_json = {**(rec.summary_json or {}), "preprocessing": meta}
        rec.last_error = None
        db.commit()
        db.refresh(rec)
        return rec, meta
    except Exception as exc:
        rec.preprocessing_status = "failed"
        rec.last_error = str(exc)
        db.commit()
        db.refresh(rec)
        raise
