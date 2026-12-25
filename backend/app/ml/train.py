"""Generate synthetic run-to-failure data and train all models.

    python -m app.ml.train
Outputs: datasets/*.csv, trained_models/* (including metrics.json)
"""
import json
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import BACKEND_DIR
from app.ml.features import (FEATURE_NAMES, HORIZON, RUL_CAP, SEQ_LEN, STAT_WINDOW,
                             window_features, anomaly_features, zmatrix)
from app.simulation.engine import MachineSim
from app.simulation.profiles import PROFILES, SENSORS

SEED = 42
MODEL_DIR = BACKEND_DIR / "trained_models"
DATA_DIR = BACKEND_DIR / "datasets"
STEP_HOURS = (0.5, 1.0)


def generate_runs(n_runs: int = 260) -> pd.DataFrame:
    rng = random.Random(SEED)
    rows = []
    for run in range(n_runs):
        profile = list(PROFILES)[run % len(PROFILES)]
        sim = MachineSim(profile, 0, rng.uniform(300, 1200), seed=SEED + run)
        step = rng.choice(STEP_HOURS)
        while not sim.failed:
            r = sim.step(step)
            rows.append({"run": run, "profile": profile, **{s: r[s] for s in SENSORS},
                         "load": r["load"], "rul_hours": sim.rul,
                         "fault": sim.fault or "none", "degradation": sim.degradation})
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().drop_duplicates()
    ok = (df[SENSORS] >= 0).all(axis=1) & df["load"].between(0, 100)
    return df[ok].reset_index(drop=True)


def split_runs(df):
    runs = np.random.RandomState(SEED).permutation(df.run.unique())
    a, b = int(len(runs) * 0.7), int(len(runs) * 0.85)
    return set(runs[:a]), set(runs[a:b]), set(runs[b:])


def build_samples(df, run_ids, stride: int):
    X_tab, X_seq, y_cls, y_rul = [], [], [], []
    for run, g in df[df.run.isin(run_ids)].groupby("run"):
        z = zmatrix(g.profile.iloc[0], g.to_dict("records"))
        loads, rul = g.load.to_numpy(), g.rul_hours.to_numpy()
        for i in range(SEQ_LEN - 1, len(g), stride):
            X_tab.append(window_features(z[i - STAT_WINDOW + 1:i + 1], loads[i - STAT_WINDOW + 1:i + 1]))
            X_seq.append(z[i - SEQ_LEN + 1:i + 1])
            y_cls.append(int(rul[i] <= HORIZON))
            y_rul.append(min(rul[i], RUL_CAP))
    return (np.array(X_tab, np.float32), np.array(X_seq, np.float32),
            np.array(y_cls), np.array(y_rul, np.float32))


def classification_metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p)}


def train_classifiers(train, val, test):
    candidates = {
        "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=10, min_samples_leaf=5,
                                               n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", random_state=SEED),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(train[0], train[2])
        results[name] = {"validation": classification_metrics(val[2], model.predict_proba(val[0])[:, 1]),
                         "test": classification_metrics(test[2], model.predict_proba(test[0])[:, 1])}
    best = max(results, key=lambda n: results[n]["validation"]["f1"])  # test set stays unbiased
    model = candidates[best]
    model.set_params(n_jobs=1)  # single-row inference is faster without thread overhead
    joblib.dump({"model": model, "name": best, "features": FEATURE_NAMES},
                MODEL_DIR / "failure_model.joblib", compress=3)
    return {"selected": best, "selection_rule": "highest validation F1", "models": results}


def train_anomaly(df, train_ids, test_ids):
    def matrix(ids):
        g = df[df.run.isin(ids)]
        z = np.vstack([zmatrix(p, x.to_dict("records")) for p, x in g.groupby("profile", sort=False)])
        meta = pd.concat([x for _, x in g.groupby("profile", sort=False)])
        return z, meta

    z_train, meta = matrix(train_ids)
    healthy = z_train[(meta.fault == "none").to_numpy() & (meta.degradation < 0.1).to_numpy()]
    healthy = healthy[np.random.RandomState(SEED).choice(len(healthy), min(20000, len(healthy)), replace=False)]
    scaler = StandardScaler().fit(anomaly_features(healthy))
    model = IsolationForest(n_estimators=150, contamination=0.01, random_state=SEED)
    model.fit(scaler.transform(anomaly_features(healthy)))
    joblib.dump({"model": model, "scaler": scaler}, MODEL_DIR / "anomaly_model.joblib", compress=3)

    z_test, meta = matrix(test_ids)
    flagged = model.predict(scaler.transform(anomaly_features(z_test))) == -1
    is_fault = (meta.fault != "none").to_numpy()
    is_healthy = (~is_fault) & (meta.degradation < 0.1).to_numpy()
    return {"injected_fault_detection_rate": float(flagged[is_fault].mean()),
            "false_positive_rate_healthy": float(flagged[is_healthy].mean())}


def train_lstm(train, val, test):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    scaler = StandardScaler().fit(train[1].reshape(-1, len(SENSORS)))

    def scale(x):
        return ((x - scaler.mean_) / scaler.scale_).astype(np.float32)

    model = tf.keras.Sequential([
        tf.keras.layers.Input((SEQ_LEN, len(SENSORS))),
        tf.keras.layers.LSTM(48),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.004), loss=tf.keras.losses.Huber(0.1))
    model.fit(scale(train[1]), train[3] / RUL_CAP, validation_data=(scale(val[1]), val[3] / RUL_CAP),
              epochs=25, batch_size=256, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    pred = np.clip(model.predict(scale(test[1]), verbose=0).ravel() * RUL_CAP, 0, RUL_CAP)
    model.save(MODEL_DIR / "rul_lstm.keras")
    joblib.dump(scaler, MODEL_DIR / "rul_scaler.joblib")
    near = test[3] <= 150
    return {"mae_hours": float(mean_absolute_error(test[3], pred)),
            "rmse_hours": float(mean_squared_error(test[3], pred) ** 0.5),
            "mae_hours_last_150h": float(mean_absolute_error(test[3][near], pred[near])),
            "target": f"min(hours until degradation reaches 1.0, {RUL_CAP:.0f})"}


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    df = clean(generate_runs())
    # ship a small sample; the full set is reproducible from the fixed seed
    df[df.run < 5].to_csv(DATA_DIR / "sample_run_to_failure.csv", index=False)
    train_ids, val_ids, test_ids = split_runs(df)  # split by run: no leakage between windows
    train, val, test = (build_samples(df, ids, 4) for ids in (train_ids, val_ids, test_ids))
    print(f"{len(df)} rows, {len(train[0])} training windows")

    metrics = {"data": "synthetic (simulator generated); not validated on real machinery",
               "rows": len(df), "horizon_hours": HORIZON,
               "failure": train_classifiers(train, val, test),
               "anomaly": train_anomaly(df, train_ids, test_ids),
               "rul": train_lstm(train, val, test)}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
