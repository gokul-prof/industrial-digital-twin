"""Train Random Forest & XGBoost on user-provided UCI AI4I 2020 dataset."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import BACKEND_DIR
from app.ml.preprocessing import ai4i

MODEL_DIR = BACKEND_DIR / "trained_models" / "failure"


def _eval(model, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    probs = model.predict_proba(x_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()
    auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else None
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": cm,
        "confusion_labels": ["No Failure (0)", "Failure (1)"],
    }


def train_failure_models(test_size: float = 0.2, random_state: int = 42) -> dict:
    clean_path = ai4i.PROCESSED_DIR / "ai4i_clean.csv"
    meta_path = ai4i.PROCESSED_DIR / "metadata.json"
    if not clean_path.exists():
        # Attempt preprocessing automatically if the raw dataset is valid.
        ai4i.preprocess_ai4i()

    df = pd.read_csv(clean_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["feature_columns"]
    target_col: str = meta["target_column"]

    if df[target_col].nunique() < 2:
        raise ValueError("AI4I target column has fewer than 2 classes; cannot train binary classifier.")

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Fit scaler strictly on training split to prevent data leakage.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = float(neg / pos)

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    results: dict[str, dict] = {}
    trained_models = {}
    for name, clf in candidates.items():
        clf.fit(X_train_s, y_train)
        results[name] = _eval(clf, X_test_s, y_test)
        trained_models[name] = clf

    # Select best model by F1 score, tie-breaking on ROC-AUC.
    selected_name = max(
        results,
        key=lambda n: (results[n]["f1"], results[n]["roc_auc"] or 0.0),
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    for name, clf in trained_models.items():
        joblib.dump(clf, MODEL_DIR / f"{name.lower()}.joblib")
    joblib.dump(
        {"name": selected_name, "model": trained_models[selected_name], "features": feature_cols},
        MODEL_DIR / "best_model.joblib",
    )

    # Save feature importances for explainability.
    best_model = trained_models[selected_name]
    importances = {}
    if hasattr(best_model, "feature_importances_"):
        importances = {
            f: round(float(v), 5)
            for f, v in zip(feature_cols, best_model.feature_importances_)
        }

    summary = {
        "task": "failure",
        "dataset_key": "AI4I",
        "dataset_source": meta["source_file"],
        "rows_total": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_balance": {"no_failure": int((y == 0).sum()), "failure": int((y == 1).sum())},
        "feature_columns": feature_cols,
        "excluded_leakage_columns": meta.get("excluded_leakage_or_id_columns", []),
        "selected_model": selected_name,
        "selection_rule": "Highest test F1 score (tie-break: ROC-AUC)",
        "models": results,
        "feature_importances": importances,
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
