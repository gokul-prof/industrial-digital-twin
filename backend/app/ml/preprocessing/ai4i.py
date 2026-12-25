"""UCI AI4I 2020 Predictive Maintenance dataset inspector and preprocessor.

Original user-provided files in backend/datasets/AI4I/ are never modified.
Processed outputs are written to backend/datasets/AI4I/_processed/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from app.core.config import BACKEND_DIR

DATASET_DIR = BACKEND_DIR / "datasets" / "AI4I"
PROCESSED_DIR = DATASET_DIR / "_processed"

# Leakage & identifier columns that MUST never be used as model input features.
ID_COLS_NORM = {"udi", "productid", "id"}
LEAKAGE_COLS_NORM = {"twf", "hdf", "pwf", "osf", "rnf", "failuretype"}
TARGET_CANDIDATES_NORM = {"machinefailure", "failure", "target"}

FEATURE_ALIASES = {
    "product_type": {"type", "producttype"},
    "air_temperature": {"airtemperaturek", "airtemperature", "airtempk", "airtemp"},
    "process_temperature": {"processtemperaturek", "processtemperature", "processtempk", "processtemp"},
    "rotational_speed": {"rotationalspeedrpm", "rotationalspeed", "rpm", "speed"},
    "torque": {"torquenm", "torque"},
    "tool_wear": {"toolwearmin", "toolwear"},
}

TYPE_MAP = {"L": 0, "M": 1, "H": 2}
NUMERIC_FEATURES = ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"]


def _norm(col: str) -> str:
    return re.sub(r"[^a-z0-9]", "", col.strip().lower())


def find_csv_file() -> Path | None:
    if not DATASET_DIR.exists():
        return None
    files = sorted(
        p for p in DATASET_DIR.rglob("*.csv")
        if "_processed" not in p.parts and p.is_file()
    )
    return files[0] if files else None


def map_columns(columns: list[str]) -> tuple[dict[str, str], str | None]:
    """Return ({canonical_name: original_col}, target_col)."""
    norm_to_orig = {_norm(c): c for c in columns}
    mapped: dict[str, str] = {}
    for canonical, aliases in FEATURE_ALIASES.items():
        for alias in aliases:
            if alias in norm_to_orig:
                mapped[canonical] = norm_to_orig[alias]
                break
    target_col = None
    for cand in ("machinefailure", "failure", "target"):
        if cand in norm_to_orig:
            target_col = norm_to_orig[cand]
            break
    return mapped, target_col


def inspect_ai4i() -> dict:
    csv_path = find_csv_file()
    if not csv_path:
        return {
            "available": False,
            "validation_status": "missing",
            "file_name": None,
            "file_format": None,
            "record_count": 0,
            "column_count": 0,
            "columns": [],
            "missing_count": 0,
            "duplicate_count": 0,
            "summary": None,
            "error": (
                "No CSV file found in backend/datasets/AI4I/. "
                "Please place the UCI AI4I 2020 CSV file (e.g. ai4i2020.csv) in that folder or upload it."
            ),
        }

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        return {
            "available": True,
            "validation_status": "invalid",
            "file_name": str(csv_path.relative_to(DATASET_DIR)),
            "file_format": "CSV",
            "record_count": 0,
            "column_count": 0,
            "columns": [],
            "missing_count": 0,
            "duplicate_count": 0,
            "summary": None,
            "error": f"Failed to read CSV file: {exc}",
        }

    cols = list(df.columns)
    mapped, target_col = map_columns(cols)
    missing_features = [f for f in NUMERIC_FEATURES if f not in mapped]
    errors = []
    if not target_col:
        errors.append("Target column ('Machine failure') not found.")
    if missing_features:
        errors.append(f"Missing expected feature columns: {', '.join(missing_features)}.")

    target_counts = {}
    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False).to_dict()
        target_counts = {str(k): int(v) for k, v in vc.items()}

    excluded = [c for c in cols if _norm(c) in (ID_COLS_NORM | LEAKAGE_COLS_NORM)]

    return {
        "available": True,
        "validation_status": "valid" if not errors else "invalid",
        "file_name": str(csv_path.relative_to(DATASET_DIR)),
        "file_format": "CSV",
        "record_count": int(len(df)),
        "column_count": int(len(cols)),
        "columns": cols,
        "missing_count": int(df.isna().sum().sum()),
        "duplicate_count": int(df.duplicated().sum()),
        "summary": {
            "mapped_features": mapped,
            "target_column": target_col,
            "excluded_columns": excluded,
            "dtypes": {c: str(dt) for c, dt in df.dtypes.items()},
            "target_distribution": target_counts,
            "file_size_bytes": csv_path.stat().st_size,
        },
        "error": "; ".join(errors) if errors else None,
    }


def preview_ai4i(limit: int = 25) -> dict:
    csv_path = find_csv_file()
    if not csv_path:
        raise FileNotFoundError("AI4I dataset file not found in backend/datasets/AI4I/.")
    df = pd.read_csv(csv_path, nrows=limit)
    return {
        "file_name": str(csv_path.relative_to(DATASET_DIR)),
        "columns": list(df.columns),
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


def preprocess_ai4i() -> dict:
    info = inspect_ai4i()
    if not info["available"] or info["validation_status"] != "valid":
        raise ValueError(info["error"] or "AI4I dataset is not valid for preprocessing.")

    csv_path = find_csv_file()
    assert csv_path is not None
    df = pd.read_csv(csv_path)
    mapped: dict[str, str] = info["summary"]["mapped_features"]
    target_col: str = info["summary"]["target_column"]

    initial_rows = len(df)
    df = df.drop_duplicates().copy()
    dups_removed = initial_rows - len(df)

    out = pd.DataFrame()
    if "product_type" in mapped:
        raw_type = df[mapped["product_type"]].astype(str).str.strip().str.upper()
        out["product_type"] = raw_type.map(TYPE_MAP)
        out["product_type"] = out["product_type"].fillna(out["product_type"].mode().iloc[0] if not out["product_type"].dropna().empty else 1).astype(int)

    for feat in NUMERIC_FEATURES:
        series = pd.to_numeric(df[mapped[feat]], errors="coerce")
        if series.isna().any():
            series = series.fillna(series.median())
        out[feat] = series.astype(float)

    target = pd.to_numeric(df[target_col], errors="coerce")
    valid_mask = target.notna()
    out = out.loc[valid_mask].copy()
    target = target.loc[valid_mask].astype(int)
    out["machine_failure"] = (target > 0).astype(int)

    feature_cols = [c for c in out.columns if c != "machine_failure"]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = PROCESSED_DIR / "ai4i_clean.csv"
    out.to_csv(clean_path, index=False)

    meta = {
        "source_file": str(csv_path.relative_to(DATASET_DIR)),
        "clean_file": str(clean_path.relative_to(DATASET_DIR)),
        "rows_before": int(initial_rows),
        "rows_after": int(len(out)),
        "duplicates_removed": int(dups_removed),
        "feature_columns": feature_cols,
        "target_column": "machine_failure",
        "excluded_leakage_or_id_columns": info["summary"]["excluded_columns"],
        "class_counts": {str(k): int(v) for k, v in out["machine_failure"].value_counts().to_dict().items()},
        "failure_rate": float(out["machine_failure"].mean()),
    }
    (PROCESSED_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
