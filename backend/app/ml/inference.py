"""Loads the trained models once and runs predictions from reading history."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np

from app.core.config import BACKEND_DIR
from app.ml.features import (RUL_CAP, anomaly_features, pad_window, window_features, zmatrix)
from app.simulation.profiles import SENSORS

MODEL_DIR = BACKEND_DIR / "trained_models"

ACTIONS = {
    "temperature": "Inspect cooling system and lubrication",
    "vibration": "Inspect bearings, alignment and mounting",
    "pressure": "Verify operating pressure, seals and valves",
    "rpm": "Check drive coupling, belt and motor controller",
}


class ModelService:
    def __init__(self):
        if not (MODEL_DIR / "rul_lstm.keras").exists():
            raise RuntimeError("Models missing. Run: python -m app.ml.train")
        import tensorflow as tf
        self.failure = joblib.load(MODEL_DIR / "failure_model.joblib")
        self.anomaly = joblib.load(MODEL_DIR / "anomaly_model.joblib")
        self.rul_scaler = joblib.load(MODEL_DIR / "rul_scaler.joblib")
        self.lstm = tf.keras.models.load_model(MODEL_DIR / "rul_lstm.keras")

    def predict_failure(self, profile: str, history: list[dict], warn=0.3, critical=0.7) -> dict:
        z = zmatrix(profile, history)
        loads = np.array([r["load"] for r in history])
        x = window_features(z, loads).reshape(1, -1)
        p = float(self.failure["model"].predict_proba(x)[0, 1])
        risk = "Critical" if p >= critical else "Warning" if p >= warn else "Healthy"
        condition = {"Critical": "Failure likely", "Warning": "Degrading", "Healthy": "Normal"}[risk]
        return {"probability": p, "risk": risk, "condition": condition,
                "confidence": max(p, 1 - p), "model_name": self.failure["name"]}

    def detect_anomaly(self, profile: str, reading: dict) -> dict:
        z = zmatrix(profile, [reading])
        x = self.anomaly["scaler"].transform(anomaly_features(z))
        model = self.anomaly["model"]
        is_anomaly = bool(model.predict(x)[0] == -1)
        score = float(-model.score_samples(x)[0])  # 0..1, higher = more unusual
        parameter = SENSORS[int(np.abs(z[0]).argmax())] if is_anomaly else "none"
        return {"score": score, "is_anomaly": is_anomaly, "parameter": parameter,
                "action": ACTIONS.get(parameter, "No action required")}

    def predict_rul(self, profile: str, history: list[dict]) -> dict:
        z = pad_window(zmatrix(profile, history))
        x = ((z - self.rul_scaler.mean_) / self.rul_scaler.scale_).astype(np.float32)[None]
        hours = float(np.clip(self.lstm(x, training=False).numpy()[0, 0] * RUL_CAP, 0, RUL_CAP))
        return {"rul_hours": hours, "capped": hours >= RUL_CAP * 0.9}
