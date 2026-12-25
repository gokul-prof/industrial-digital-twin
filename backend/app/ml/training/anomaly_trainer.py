"""Train Isolation Forest on user-provided NASA IMS Bearing vibration features."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.core.config import BACKEND_DIR
from app.ml.preprocessing import nasa_ims

MODEL_DIR = BACKEND_DIR / "trained_models" / "anomaly"


def train_anomaly_model(
    contamination: float = 0.03,
    healthy_fraction: float = 0.5,
    max_files: int | None = None,
    random_state: int = 42,
) -> dict:
    feat_path = nasa_ims.PROCESSED_DIR / "ims_features.csv"
    meta_path = nasa_ims.PROCESSED_DIR / "metadata.json"
    if not feat_path.exists():
        nasa_ims.preprocess_ims(max_files=max_files)

    df = pd.read_csv(feat_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["feature_columns"]

    if len(df) < 10:
        raise ValueError("Need at least 10 extracted IMS vibration records to train Isolation Forest.")

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    split_idx = max(5, int(len(X) * healthy_fraction))
    X_healthy = X[:split_idx]

    # Fit scaler and Isolation Forest strictly on early baseline segment (healthy operation).
    scaler = StandardScaler()
    X_healthy_s = scaler.fit_transform(X_healthy)
    X_all_s = scaler.transform(X)

    model = IsolationForest(
        n_estimators=250,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_healthy_s)

    preds = model.predict(X_all_s)  # 1 = normal, -1 = anomaly
    scores = -model.score_samples(X_all_s)  # higher = more anomalous
    is_anom = preds == -1

    baseline_rate = float(is_anom[:split_idx].mean())
    late_start = int(len(X) * 0.8)
    late_rate = float(is_anom[late_start:].mean()) if late_start < len(X) else float(is_anom.mean())

    # Store degradation curve summary (downsampled cleanly to <= 300 points for charts).
    step = max(1, len(df) // 300)
    rms_cols = [c for c in feature_cols if c.endswith("_rms")]
    kurt_cols = [c for c in feature_cols if c.endswith("_kurtosis")]
    trend = []
    for i in range(0, len(df), step):
        row = df.iloc[i]
        trend.append({
            "index": int(row["file_index"]),
            "file_name": str(row["file_name"]),
            "score": round(float(scores[i]), 5),
            "is_anomaly": bool(is_anom[i]),
            "mean_rms": round(float(row[rms_cols].mean()), 6) if rms_cols else None,
            "max_kurtosis": round(float(row[kurt_cols].max()), 4) if kurt_cols else None,
        })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": feature_cols,
            "baseline_mean": scaler.mean_.tolist(),
            "baseline_std": np.where(scaler.scale_ == 0, 1.0, scaler.scale_).tolist(),
        },
        MODEL_DIR / "isolation_forest.joblib",
    )

    summary = {
        "task": "anomaly",
        "model_name": "IsolationForest",
        "dataset_key": "NASA_IMS",
        "dataset_source": meta.get("test_set", "NASA_IMS"),
        "records_total": int(len(df)),
        "healthy_baseline_records": int(split_idx),
        "feature_count": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "contamination": float(contamination),
        "total_anomalies_detected": int(is_anom.sum()),
        "anomaly_rate_overall": float(is_anom.mean()),
        "anomaly_rate_baseline": baseline_rate,
        "anomaly_rate_late_stage": late_rate,
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "trend": trend,
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
