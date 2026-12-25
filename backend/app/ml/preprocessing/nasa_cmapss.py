"""NASA C-MAPSS turbofan engine degradation dataset inspector and preprocessor.

Supports FD001..FD004 subsets (train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt).
All RUL targets are expressed in engine operating CYCLES (not hours).
Original user-provided files are never modified.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from app.core.config import BACKEND_DIR

DATASET_DIR = BACKEND_DIR / "datasets" / "NASA_CMAPSS"
PROCESSED_DIR = DATASET_DIR / "_processed"

CMAPSS_COLUMNS = (
    ["unit_number", "time_in_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]


def discover_subsets() -> dict[str, dict[str, Path]]:
    """Find available FD001..FD004 train/test/RUL file triplets."""
    if not DATASET_DIR.exists():
        return {}
    found: dict[str, dict[str, Path]] = {}
    pat = re.compile(r"^(train|test|rul)_(fd00[1-4])\.txt$", re.IGNORECASE)
    for path in sorted(DATASET_DIR.rglob("*.txt")):
        if "_processed" in path.parts or not path.is_file():
            continue
        m = pat.match(path.name)
        if not m:
            continue
        kind = m.group(1).lower()
        subset = m.group(2).upper()
        found.setdefault(subset, {})[kind] = path
    return found


def read_cmapss_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # Drop trailing empty/NaN columns caused by trailing spaces in standard NASA files.
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(CMAPSS_COLUMNS):
        raise ValueError(
            f"{path.name} has {df.shape[1]} columns; expected {len(CMAPSS_COLUMNS)} "
            "(unit, cycle, 3 operational settings, 21 sensors)."
        )
    df.columns = CMAPSS_COLUMNS
    df["unit_number"] = pd.to_numeric(df["unit_number"], errors="raise").astype(int)
    df["time_in_cycles"] = pd.to_numeric(df["time_in_cycles"], errors="raise").astype(int)
    for c in OP_COLS + SENSOR_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def read_rul_file(path: Path) -> list[int]:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    return [int(v) for v in pd.to_numeric(df.iloc[:, 0], errors="raise").tolist()]


def inspect_cmapss() -> dict:
    subsets = discover_subsets()
    if not subsets:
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
                "No NASA C-MAPSS files found in backend/datasets/NASA_CMAPSS/. "
                "Please place train_FD001.txt, test_FD001.txt, and RUL_FD001.txt (or FD002-FD004)."
            ),
        }

    selected = "FD001" if "FD001" in subsets else sorted(subsets)[0]
    files = subsets[selected]
    missing_parts = [k for k in ("train", "test", "rul") if k not in files]
    if "train" not in files:
        return {
            "available": True,
            "validation_status": "invalid",
            "file_name": ", ".join(p.name for p in files.values()),
            "file_format": "Whitespace-delimited TXT",
            "record_count": 0,
            "column_count": 0,
            "columns": [],
            "missing_count": 0,
            "duplicate_count": 0,
            "summary": {"subsets": {k: sorted(v.keys()) for k, v in subsets.items()}},
            "error": f"Subset {selected} is missing required files: {', '.join(missing_parts)}.",
        }

    try:
        train_df = read_cmapss_table(files["train"])
        test_rows = 0
        test_units = 0
        rul_count = 0
        if "test" in files:
            test_df = read_cmapss_table(files["test"])
            test_rows = int(len(test_df))
            test_units = int(test_df["unit_number"].nunique())
        if "rul" in files:
            rul_vals = read_rul_file(files["rul"])
            rul_count = len(rul_vals)
            if test_units and rul_count != test_units:
                missing_parts.append(f"RUL length mismatch ({rul_count} vs {test_units} test engines)")
    except Exception as exc:
        return {
            "available": True,
            "validation_status": "invalid",
            "file_name": files["train"].name,
            "file_format": "Whitespace-delimited TXT",
            "record_count": 0,
            "column_count": 0,
            "columns": [],
            "missing_count": 0,
            "duplicate_count": 0,
            "summary": {"subsets": {k: sorted(v.keys()) for k, v in subsets.items()}},
            "error": f"Failed to parse C-MAPSS files: {exc}",
        }

    return {
        "available": True,
        "validation_status": "valid" if not missing_parts else "invalid",
        "file_name": ", ".join(p.name for p in files.values()),
        "file_format": "Whitespace-delimited TXT",
        "record_count": int(len(train_df)),
        "column_count": len(CMAPSS_COLUMNS),
        "columns": CMAPSS_COLUMNS,
        "missing_count": int(train_df.isna().sum().sum()),
        "duplicate_count": int(train_df.duplicated().sum()),
        "summary": {
            "selected_subset": selected,
            "subsets": {k: sorted(v.keys()) for k, v in subsets.items()},
            "train_engines": int(train_df["unit_number"].nunique()),
            "test_engines": test_units,
            "test_rows": test_rows,
            "rul_entries": rul_count,
            "rul_unit": "cycles",
            "max_train_cycles": int(train_df.groupby("unit_number")["time_in_cycles"].max().max()),
            "min_train_cycles": int(train_df.groupby("unit_number")["time_in_cycles"].max().min()),
        },
        "error": f"Incomplete {selected} subset: {', '.join(missing_parts)}" if missing_parts else None,
    }


def preview_cmapss(subset: str | None = None, limit: int = 25) -> dict:
    subsets = discover_subsets()
    if not subsets:
        raise FileNotFoundError("NASA C-MAPSS files not found in backend/datasets/NASA_CMAPSS/.")
    selected = subset if (subset and subset in subsets) else ("FD001" if "FD001" in subsets else sorted(subsets)[0])
    train_path = subsets[selected].get("train")
    if not train_path:
        raise FileNotFoundError(f"train_{selected}.txt not found.")
    df = read_cmapss_table(train_path).head(limit)
    return {
        "file_name": train_path.name,
        "columns": list(df.columns),
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


def preprocess_cmapss(subset: str = "FD001", rul_cap: int = 125) -> dict:
    subsets = discover_subsets()
    if subset not in subsets:
        raise ValueError(f"Subset {subset} not found in backend/datasets/NASA_CMAPSS/. Available: {sorted(subsets)}")
    files = subsets[subset]
    for required in ("train", "test", "rul"):
        if required not in files:
            raise ValueError(f"Missing {required}_{subset}.txt in backend/datasets/NASA_CMAPSS/.")

    train_df = read_cmapss_table(files["train"]).dropna().copy()
    test_df = read_cmapss_table(files["test"]).dropna().copy()
    rul_true = read_rul_file(files["rul"])

    # Compute piecewise-linear RUL target strictly from train trajectories (in cycles).
    max_cycle = train_df.groupby("unit_number")["time_in_cycles"].transform("max")
    train_df["rul_cycles"] = (max_cycle - train_df["time_in_cycles"]).clip(lower=0, upper=rul_cap).astype(float)

    # Select informative features strictly using training variance (no leakage from test set).
    candidate_cols = OP_COLS + SENSOR_COLS
    stds = train_df[candidate_cols].std()
    selected_features = [c for c in candidate_cols if float(stds[c]) > 1e-6]
    dropped_constant = [c for c in candidate_cols if c not in selected_features]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_out = PROCESSED_DIR / f"train_{subset}_clean.csv"
    test_out = PROCESSED_DIR / f"test_{subset}_clean.csv"
    rul_out = PROCESSED_DIR / f"rul_{subset}.json"
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)
    rul_out.write_text(json.dumps(rul_true), encoding="utf-8")

    meta = {
        "subset": subset,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_engines": int(train_df["unit_number"].nunique()),
        "test_engines": int(test_df["unit_number"].nunique()),
        "rul_cap_cycles": int(rul_cap),
        "rul_unit": "cycles",
        "selected_features": selected_features,
        "dropped_constant_columns": dropped_constant,
        "processed_train_file": str(train_out.relative_to(DATASET_DIR)),
        "processed_test_file": str(test_out.relative_to(DATASET_DIR)),
    }
    (PROCESSED_DIR / f"metadata_{subset}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
