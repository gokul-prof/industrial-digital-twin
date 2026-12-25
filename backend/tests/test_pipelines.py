"""Tests for dataset inspection, preprocessing, training, health scoring, and alerts.

Uses temporary directories for parser verification — NEVER writes synthetic data into backend/datasets/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.ml.preprocessing import ai4i, nasa_cmapss, nasa_ims
from app.ml.training import anomaly_trainer, failure_trainer
from app.services import health as health_service
from app.simulation.engine import MachineSim


def test_empty_dataset_folders_report_missing():
    # Confirm real dataset inspectors clearly report missing state when folders are empty.
    for mod, fn in [(ai4i, ai4i.inspect_ai4i), (nasa_ims, nasa_ims.inspect_ims), (nasa_cmapss, nasa_cmapss.inspect_cmapss)]:
        info = fn()
        if not info["available"]:
            assert info["validation_status"] == "missing"
            assert info["error"]


def test_ai4i_preprocess_and_train_in_tmp(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "AI4I"
    proc_dir = ds_dir / "_processed"
    model_dir = tmp_path / "models_failure"
    ds_dir.mkdir(parents=True)

    # Minimal schema-faithful fixture in tmp_path only (never written to backend/datasets).
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "UDI": range(1, n + 1),
        "Product ID": [f"M{i:05d}" for i in range(n)],
        "Type": rng.choice(["L", "M", "H"], size=n),
        "Air temperature [K]": rng.normal(300, 2, size=n),
        "Process temperature [K]": rng.normal(310, 2, size=n),
        "Rotational speed [rpm]": rng.normal(1500, 120, size=n),
        "Torque [Nm]": rng.normal(40, 8, size=n),
        "Tool wear [min]": rng.integers(0, 220, size=n),
        "TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0,
    })
    df["Machine failure"] = ((df["Torque [Nm]"] > 46) & (df["Tool wear [min]"] > 100)).astype(int)
    if df["Machine failure"].sum() < 10:
        df.loc[:14, "Machine failure"] = 1
    df.to_csv(ds_dir / "ai4i_fixture.csv", index=False)

    monkeypatch.setattr(ai4i, "DATASET_DIR", ds_dir)
    monkeypatch.setattr(ai4i, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(failure_trainer, "MODEL_DIR", model_dir)

    info = ai4i.inspect_ai4i()
    assert info["validation_status"] == "valid"
    assert info["record_count"] == n

    meta = ai4i.preprocess_ai4i()
    # Leakage/ID columns must never appear in feature_columns
    for forbidden in ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "machine_failure"):
        assert forbidden not in meta["feature_columns"]

    res = failure_trainer.train_failure_models(test_size=0.25, random_state=42)
    assert res["selected_model"] in ("RandomForest", "XGBoost")
    assert "confusion_matrix" in res["models"]["RandomForest"]
    assert (model_dir / "best_model.joblib").exists()
    assert (model_dir / "scaler.joblib").exists()


def test_nasa_ims_extract_and_train_in_tmp(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "NASA_IMS"
    test_dir = ds_dir / "2nd_test"
    proc_dir = ds_dir / "_processed"
    model_dir = tmp_path / "models_anomaly"
    test_dir.mkdir(parents=True)

    rng = np.random.default_rng(11)
    for i in range(18):
        scale = 0.05 if i < 12 else 0.45
        arr = rng.normal(0, scale, size=(200, 4))
        fpath = test_dir / f"2004.02.12.10.{i:02d}.00"
        np.savetxt(fpath, arr, delimiter="\t")

    monkeypatch.setattr(nasa_ims, "DATASET_DIR", ds_dir)
    monkeypatch.setattr(nasa_ims, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(anomaly_trainer, "MODEL_DIR", model_dir)

    info = nasa_ims.inspect_ims()
    assert info["validation_status"] == "valid"
    assert info["column_count"] == 4

    meta = nasa_ims.preprocess_ims()
    assert meta["files_processed"] == 18
    assert len(meta["feature_columns"]) == 4 * 8  # 8 required stats per channel

    res = anomaly_trainer.train_anomaly_model(contamination=0.05, healthy_fraction=0.55)
    assert res["model_name"] == "IsolationForest"
    assert (model_dir / "isolation_forest.joblib").exists()


def test_nasa_cmapss_inspect_and_preprocess_in_tmp(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "NASA_CMAPSS"
    proc_dir = ds_dir / "_processed"
    ds_dir.mkdir(parents=True)

    rng = np.random.default_rng(5)

    def make_table(units, cycles):
        rows = []
        for u in range(1, units + 1):
            for c in range(1, cycles + 1):
                ops = [0.001 * rng.normal(), 0.0002 * rng.normal(), 100.0]
                sensors = [float(i + c * 0.01 + rng.normal(0, 0.1)) for i in range(1, 22)]
                sensors[0] = 518.67  # constant sensor should be dropped automatically
                rows.append([u, c, *ops, *sensors])
        return rows

    np.savetxt(ds_dir / "train_FD001.txt", make_table(3, 40), fmt="%g")
    np.savetxt(ds_dir / "test_FD001.txt", make_table(2, 35), fmt="%g")
    np.savetxt(ds_dir / "RUL_FD001.txt", [15, 28], fmt="%d")

    monkeypatch.setattr(nasa_cmapss, "DATASET_DIR", ds_dir)
    monkeypatch.setattr(nasa_cmapss, "PROCESSED_DIR", proc_dir)

    info = nasa_cmapss.inspect_cmapss()
    assert info["validation_status"] == "valid"
    assert info["summary"]["rul_unit"] == "cycles"

    meta = nasa_cmapss.preprocess_cmapss(subset="FD001", rul_cap=125)
    assert "sensor_1" in meta["dropped_constant_columns"]
    assert meta["rul_unit"] == "cycles"
    assert meta["train_rows"] == 120


def test_health_and_recommendations_rule_based():
    sim = MachineSim("pump", 750, 800)
    history = [sim.step(0.5) for _ in range(30)]
    hp = health_service.evaluate("pump", history, health_service.DEFAULTS)
    assert 0 <= hp["score"] <= 100
    assert hp["data_source"] == "simulated"
    assert "not an ML prediction" in hp["explanation"]
    recs, alerts = health_service.recommendations_and_alerts(hp, history, "pump")
    assert isinstance(recs, list) and isinstance(alerts, list)
