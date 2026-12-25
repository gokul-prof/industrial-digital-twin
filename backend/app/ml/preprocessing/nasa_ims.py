"""NASA IMS Bearing vibration dataset inspector and time-domain feature extractor.

Supports 1st_test (8 channels), 2nd_test (4 channels), 3rd_test (4 channels),
or flat tab/space/CSV vibration signal files placed inside backend/datasets/NASA_IMS/.
Original user-provided files are never modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from app.core.config import BACKEND_DIR

DATASET_DIR = BACKEND_DIR / "datasets" / "NASA_IMS"
PROCESSED_DIR = DATASET_DIR / "_processed"

STAT_NAMES = ["mean", "std", "rms", "kurtosis", "skewness", "peak_to_peak", "max", "min"]
IGNORED_EXTS = {".md", ".txt", ".json", ".pdf", ".png", ".jpg", ".zip", ".rar", ".7z"}


def _is_signal_file(path: Path) -> bool:
    if not path.is_file() or "_processed" in path.parts:
        return False
    if path.name.startswith(".") or path.name.lower() in {"readme", "license"}:
        return False
    # IMS raw files have timestamp names like '2003.10.22.12.06.24' (no standard extension) or .csv
    if path.suffix.lower() in IGNORED_EXTS and not path.name[0].isdigit():
        return False
    return path.stat().st_size > 0


def discover_test_sets() -> dict[str, list[Path]]:
    """Group vibration signal files by immediate subfolder (e.g. 1st_test, 2nd_test, 3rd_test)."""
    if not DATASET_DIR.exists():
        return {}
    groups: dict[str, list[Path]] = {}
    for path in sorted(DATASET_DIR.rglob("*")):
        if not _is_signal_file(path):
            continue
        rel = path.relative_to(DATASET_DIR)
        group = rel.parts[0] if len(rel.parts) > 1 else "root"
        groups.setdefault(group, []).append(path)
    return {k: sorted(v, key=lambda p: p.name) for k, v in groups.items()}


def read_signal_file(path: Path) -> pd.DataFrame:
    """Read a single IMS vibration signal file regardless of tab, whitespace, or comma delimiter."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        sample_lines = [f.readline() for _ in range(5)]
    sample_lines = [ln for ln in sample_lines if ln.strip()]
    if not sample_lines:
        raise ValueError(f"Empty signal file: {path.name}")

    first = sample_lines[0]
    if "," in first:
        df = pd.read_csv(path, header=None, na_values=["", "NaN", "nan", "null"])
        # Handle optional header row
        if df.iloc[0].apply(lambda v: isinstance(v, str) and not _looks_float(v)).any():
            df = pd.read_csv(path, na_values=["", "NaN", "nan", "null"])
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None, engine="python", na_values=["", "NaN", "nan", "null"])
        if df.iloc[0].apply(lambda v: isinstance(v, str) and not _looks_float(v)).any():
            df = pd.read_csv(path, sep=r"\s+", engine="python", na_values=["", "NaN", "nan", "null"])

    numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] == 0 or len(numeric) == 0:
        raise ValueError(f"No numeric vibration channels parsed from {path.name}")
    numeric.columns = [f"ch{i + 1}" for i in range(numeric.shape[1])]
    return numeric


def _looks_float(val: str) -> bool:
    try:
        float(val)
        return True
    except ValueError:
        return False


def extract_file_features(df: pd.DataFrame) -> tuple[dict[str, float], int]:
    """Compute Mean, Std, RMS, Kurtosis, Skewness, Peak-to-Peak, Max, Min per channel."""
    features: dict[str, float] = {}
    missing = int(df.isna().sum().sum())
    for col in df.columns:
        vals = df[col].dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            for s in STAT_NAMES:
                features[f"{col}_{s}"] = 0.0
            continue
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        rms_v = float(np.sqrt(np.mean(np.square(vals))))
        max_v = float(np.max(vals))
        min_v = float(np.min(vals))
        kurt_v = float(kurtosis(vals, fisher=False)) if vals.size > 3 and std_v > 0 else 0.0
        skew_v = float(skew(vals)) if vals.size > 2 and std_v > 0 else 0.0
        features[f"{col}_mean"] = mean_v
        features[f"{col}_std"] = std_v
        features[f"{col}_rms"] = rms_v
        features[f"{col}_kurtosis"] = kurt_v
        features[f"{col}_skewness"] = skew_v
        features[f"{col}_peak_to_peak"] = max_v - min_v
        features[f"{col}_max"] = max_v
        features[f"{col}_min"] = min_v
    return features, missing


def inspect_ims() -> dict:
    groups = discover_test_sets()
    if not groups:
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
                "No NASA IMS vibration signal files found in backend/datasets/NASA_IMS/. "
                "Please place extracted IMS folder(s) (e.g. 1st_test, 2nd_test, 3rd_test) or CSV signal files there."
            ),
        }

    # Prefer 2nd_test (4 bearings, clean classic run-to-failure), else largest group.
    selected_group = "2nd_test" if "2nd_test" in groups else max(groups, key=lambda k: len(groups[k]))
    files = groups[selected_group]
    sample_file = files[0]
    try:
        sample_df = read_signal_file(sample_file)
    except Exception as exc:
        return {
            "available": True,
            "validation_status": "invalid",
            "file_name": f"{selected_group}/ ({len(files)} files)",
            "file_format": "Vibration Signal Text/CSV",
            "record_count": len(files),
            "column_count": 0,
            "columns": [],
            "missing_count": 0,
            "duplicate_count": 0,
            "summary": {"test_sets": {k: len(v) for k, v in groups.items()}},
            "error": f"Failed to parse sample file '{sample_file.name}': {exc}",
        }

    channels = list(sample_df.columns)
    feature_cols = [f"{ch}_{stat}" for ch in channels for stat in STAT_NAMES]
    processed_exists = (PROCESSED_DIR / "ims_features.csv").exists()

    return {
        "available": True,
        "validation_status": "valid",
        "file_name": f"{selected_group}/ ({len(files)} signal files)",
        "file_format": "Multi-channel Vibration Text/CSV",
        "record_count": len(files),
        "column_count": len(channels),
        "columns": channels,
        "missing_count": int(sample_df.isna().sum().sum()),
        "duplicate_count": 0,
        "summary": {
            "selected_test_set": selected_group,
            "test_sets": {k: len(v) for k, v in groups.items()},
            "sample_file": sample_file.name,
            "samples_per_file": int(len(sample_df)),
            "extracted_feature_names": feature_cols,
            "processed_ready": processed_exists,
        },
        "error": None,
    }


def preview_ims(limit: int = 25) -> dict:
    processed = PROCESSED_DIR / "ims_features.csv"
    if processed.exists():
        df = pd.read_csv(processed, nrows=limit)
        return {
            "file_name": "_processed/ims_features.csv",
            "columns": list(df.columns),
            "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
        }
    groups = discover_test_sets()
    if not groups:
        raise FileNotFoundError("NASA IMS dataset files not found in backend/datasets/NASA_IMS/.")
    selected_group = "2nd_test" if "2nd_test" in groups else max(groups, key=lambda k: len(groups[k]))
    sample_file = groups[selected_group][0]
    df = read_signal_file(sample_file).head(limit)
    return {
        "file_name": f"{selected_group}/{sample_file.name}",
        "columns": list(df.columns),
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


def preprocess_ims(test_set: str | None = None, max_files: int | None = None) -> dict:
    groups = discover_test_sets()
    if not groups:
        raise ValueError("No NASA IMS vibration files found in backend/datasets/NASA_IMS/.")

    if test_set and test_set in groups:
        selected_group = test_set
    else:
        selected_group = "2nd_test" if "2nd_test" in groups else max(groups, key=lambda k: len(groups[k]))

    files = groups[selected_group]
    if max_files and len(files) > max_files:
        # Evenly sample across the full degradation trajectory rather than truncating the tail.
        idxs = np.linspace(0, len(files) - 1, max_files, dtype=int)
        files = [files[i] for i in idxs]

    rows: list[dict] = []
    skipped = 0
    total_missing = 0
    expected_cols = None
    for idx, fpath in enumerate(files):
        try:
            sig_df = read_signal_file(fpath)
            if expected_cols is None:
                expected_cols = sig_df.shape[1]
            if sig_df.shape[1] != expected_cols:
                skipped += 1
                continue
            feats, missing = extract_file_features(sig_df)
            total_missing += missing
            row = {"file_index": idx, "file_name": fpath.name, **feats}
            rows.append(row)
        except Exception:
            skipped += 1

    if len(rows) < 10:
        raise ValueError(
            f"Only {len(rows)} valid vibration files could be parsed from '{selected_group}' (need >= 10)."
        )

    feat_df = pd.DataFrame(rows)
    feature_cols = [c for c in feat_df.columns if c not in {"file_index", "file_name"}]
    feat_df[feature_cols] = feat_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "ims_features.csv"
    feat_df.to_csv(out_path, index=False)

    meta = {
        "test_set": selected_group,
        "files_processed": int(len(rows)),
        "files_skipped": int(skipped),
        "channel_count": int(expected_cols or 0),
        "feature_columns": feature_cols,
        "missing_values_handled": int(total_missing),
        "processed_file": str(out_path.relative_to(DATASET_DIR)),
        "available_test_sets": {k: len(v) for k, v in groups.items()},
    }
    (PROCESSED_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
