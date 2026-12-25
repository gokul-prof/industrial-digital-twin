"""Unified inference service for real-dataset trained models.

Gracefully handles untrained models: never fabricates predictions or falls back to random values.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.core.config import BACKEND_DIR
from app.ml.preprocessing import ai4i, nasa_cmapss, nasa_ims

FAILURE_DIR = BACKEND_DIR / "trained_models" / "failure"
ANOMALY_DIR = BACKEND_DIR / "trained_models" / "anomaly"
RUL_DIR = BACKEND_DIR / "trained_models" / "rul"


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


class ModelRegistry:
    def __init__(self):
        self.failure_bundle: dict | None = None
        self.failure_scaler = None
        self.failure_metrics: dict | None = None

        self.anomaly_bundle: dict | None = None
        self.anomaly_metrics: dict | None = None

        self.rul_model = None
        self.rul_scaler = None
        self.rul_config: dict | None = None
        self.rul_metrics: dict | None = None

        self.reload()

    def reload(self) -> None:
        # AI4I Failure model
        self.failure_bundle = None
        self.failure_scaler = None
        self.failure_metrics = _read_json(FAILURE_DIR / "metrics.json")
        if (FAILURE_DIR / "best_model.joblib").exists() and (FAILURE_DIR / "scaler.joblib").exists():
            try:
                self.failure_bundle = joblib.load(FAILURE_DIR / "best_model.joblib")
                self.failure_scaler = joblib.load(FAILURE_DIR / "scaler.joblib")
            except Exception:
                self.failure_bundle = None

        # NASA IMS Anomaly model
        self.anomaly_bundle = None
        self.anomaly_metrics = _read_json(ANOMALY_DIR / "metrics.json")
        if (ANOMALY_DIR / "isolation_forest.joblib").exists():
            try:
                self.anomaly_bundle = joblib.load(ANOMALY_DIR / "isolation_forest.joblib")
            except Exception:
                self.anomaly_bundle = None

        # NASA C-MAPSS RUL LSTM model
        self.rul_model = None
        self.rul_scaler = None
        self.rul_config = _read_json(RUL_DIR / "config.json")
        self.rul_metrics = _read_json(RUL_DIR / "metrics.json")
        if (RUL_DIR / "rul_lstm.keras").exists() and (RUL_DIR / "scaler.joblib").exists() and self.rul_config:
            try:
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
                import tensorflow as tf
                self.rul_model = tf.keras.models.load_model(RUL_DIR / "rul_lstm.keras")
                self.rul_scaler = joblib.load(RUL_DIR / "scaler.joblib")
            except Exception:
                self.rul_model = None

    def status(self) -> dict:
        tf_available = False
        try:
            import importlib.util
            tf_available = importlib.util.find_spec("tensorflow") is not None
        except Exception:
            tf_available = False

        return {
            "failure": {
                "ready": self.failure_bundle is not None,
                "model_name": self.failure_bundle["name"] if self.failure_bundle else None,
                "dataset_key": "AI4I",
                "dataset_source": (self.failure_metrics or {}).get("dataset_source"),
                "trained_at": (self.failure_metrics or {}).get("trained_at"),
            },
            "anomaly": {
                "ready": self.anomaly_bundle is not None,
                "model_name": "IsolationForest" if self.anomaly_bundle else None,
                "dataset_key": "NASA_IMS",
                "dataset_source": (self.anomaly_metrics or {}).get("dataset_source"),
                "trained_at": (self.anomaly_metrics or {}).get("trained_at"),
            },
            "rul": {
                "ready": self.rul_model is not None,
                "model_name": "LSTM" if self.rul_model else None,
                "dataset_key": "NASA_CMAPSS",
                "dataset_source": (self.rul_metrics or {}).get("dataset_source"),
                "rul_unit": "cycles",
                "trained_at": (self.rul_metrics or {}).get("trained_at"),
                "tensorflow_installed": tf_available,
            },
        }

    def all_metrics(self) -> dict:
        return {
            "failure": self.failure_metrics,
            "anomaly": self.anomaly_metrics,
            "rul": self.rul_metrics,
        }

    def predict_failure(self, payload: dict, warn: float = 0.3, critical: float = 0.7) -> dict:
        if not self.failure_bundle or not self.failure_scaler:
            raise RuntimeError(
                "Failure prediction model is not trained yet. Upload/place the AI4I 2020 dataset and run training."
            )
        features: list[str] = self.failure_bundle["features"]
        row = []
        for col in features:
            if col == "product_type":
                t = str(payload.get("product_type", "M")).strip().upper()
                row.append(float(ai4i.TYPE_MAP.get(t, 1)))
            else:
                if col not in payload:
                    raise ValueError(f"Missing required feature: {col}")
                row.append(float(payload[col]))
        x = self.failure_scaler.transform(np.asarray([row], dtype=np.float64))
        prob = float(self.failure_bundle["model"].predict_proba(x)[0, 1])
        risk = "Critical" if prob >= critical else "Warning" if prob >= warn else "Healthy"
        condition = {"Critical": "Failure likely", "Warning": "Degrading / At Risk", "Healthy": "Normal"}[risk]
        return {
            "probability": prob,
            "condition": condition,
            "risk": risk,
            "confidence": max(prob, 1.0 - prob),
            "model_name": self.failure_bundle["name"],
            "dataset_source": f"AI4I ({(self.failure_metrics or {}).get('dataset_source', 'user-provided')})",
            "input_features": dict(zip(features, row)),
        }

    def detect_anomaly(self, features: dict[str, float] | None = None, sample_index: int | None = None) -> dict:
        if not self.anomaly_bundle:
            raise RuntimeError(
                "Anomaly detection model is not trained yet. Upload/place the NASA IMS dataset and run training."
            )
        cols: list[str] = self.anomaly_bundle["features"]
        if sample_index is not None:
            feat_path = nasa_ims.PROCESSED_DIR / "ims_features.csv"
            if not feat_path.exists():
                raise FileNotFoundError("Preprocessed NASA IMS feature file not found.")
            df = pd.read_csv(feat_path)
            if sample_index < 0 or sample_index >= len(df):
                raise IndexError(f"sample_index must be between 0 and {len(df) - 1}.")
            row_vals = {c: float(df.iloc[sample_index][c]) for c in cols}
        elif features:
            missing = [c for c in cols if c not in features]
            if missing:
                raise ValueError(f"Missing vibration feature(s): {', '.join(missing[:6])}")
            row_vals = {c: float(features[c]) for c in cols}
        else:
            raise ValueError("Provide either 'features' or 'sample_index' for anomaly detection.")

        arr = np.asarray([[row_vals[c] for c in cols]], dtype=np.float64)
        scaled = self.anomaly_bundle["scaler"].transform(arr)
        model = self.anomaly_bundle["model"]
        is_anomaly = bool(model.predict(scaled)[0] == -1)
        score = float(-model.score_samples(scaled)[0])

        # Identify which vibration feature deviated most from healthy baseline.
        z_abs = np.abs(scaled[0])
        top_idx = int(np.argmax(z_abs))
        abnormal_param = cols[top_idx] if is_anomaly else "none"
        action = (
            f"Abnormal vibration pattern detected on {abnormal_param}. "
            "An anomaly does not guarantee failure — schedule bearing inspection and verify trends."
            if is_anomaly
            else "No abnormal vibration condition detected."
        )
        return {
            "score": score,
            "is_anomaly": is_anomaly,
            "status": "Anomalous" if is_anomaly else "Normal",
            "parameter": abnormal_param,
            "action": action,
            "model_name": "IsolationForest",
            "dataset_source": f"NASA IMS ({(self.anomaly_metrics or {}).get('dataset_source', 'user-provided')})",
            "feature_values": row_vals,
        }

    def predict_rul(
        self,
        subset: str = "FD001",
        unit_number: int | None = None,
        sequence: list[dict[str, float]] | None = None,
    ) -> dict:
        if self.rul_model is None or self.rul_scaler is None or not self.rul_config:
            raise RuntimeError(
                "RUL LSTM model is not trained yet. Upload/place the NASA C-MAPSS dataset and run training."
            )
        seq_len: int = self.rul_config["sequence_length"]
        rul_cap: int = self.rul_config["rul_cap_cycles"]
        features: list[str] = self.rul_config["feature_columns"]
        trained_subset: str = self.rul_config["subset"]

        if unit_number is not None:
            test_path = nasa_cmapss.PROCESSED_DIR / f"test_{trained_subset}_clean.csv"
            if not test_path.exists():
                raise FileNotFoundError(f"Preprocessed test file for {trained_subset} not found.")
            df = pd.read_csv(test_path)
            grp = df[df["unit_number"] == unit_number].sort_values("time_in_cycles")
            if grp.empty:
                raise ValueError(f"Engine unit {unit_number} not found in {trained_subset} test set.")
            if len(grp) < 1:
                raise ValueError("Insufficient sequence history for RUL estimation.")
            raw_seq = grp[features].to_numpy(dtype=np.float64)
            actual_note = f"Test unit {unit_number} ({len(grp)} cycles available)"
        elif sequence is not None:
            if len(sequence) < seq_len:
                raise ValueError(
                    f"Insufficient historical sequence length ({len(sequence)} cycles). "
                    f"This trained LSTM requires at least {seq_len} cycles for a valid RUL estimate."
                )
            rows = []
            for step in sequence[-seq_len:]:
                missing = [f for f in features if f not in step]
                if missing:
                    raise ValueError(f"Sequence step missing required sensors: {', '.join(missing[:6])}")
                rows.append([float(step[f]) for f in features])
            raw_seq = np.asarray(rows, dtype=np.float64)
            actual_note = f"Custom sequence ({len(sequence)} cycles provided)"
        else:
            raise ValueError("Provide either 'unit_number' (test replay) or a 'sequence' of engine sensor cycles.")

        scaled = self.rul_scaler.transform(raw_seq).astype(np.float32)
        if len(scaled) < seq_len:
            pad = np.repeat(scaled[:1], seq_len - len(scaled), axis=0)
            window = np.vstack([pad, scaled])
        else:
            window = scaled[-seq_len:]

        rul_val = float(np.clip(self.rul_model(window[None], training=False).numpy()[0, 0], 0.0, float(rul_cap)))
        trend = "Critical" if rul_val <= 25 else "Degrading" if rul_val <= 60 else "Stable"
        return {
            "rul_value": round(rul_val, 1),
            "rul_unit": "cycles",
            "capped": rul_val >= rul_cap * 0.95,
            "trend": trend,
            "note": f"{actual_note}. Estimates are in operating cycles, not guaranteed failure dates.",
            "model_name": "LSTM",
            "dataset_source": f"NASA C-MAPSS ({trained_subset})",
        }


models = ModelRegistry()
