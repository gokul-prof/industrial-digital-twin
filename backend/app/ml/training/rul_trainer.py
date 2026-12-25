"""Train LSTM model on user-provided NASA C-MAPSS turbofan dataset.

All RUL predictions and evaluation metrics (MAE, RMSE) are strictly in CYCLES.
Data leakage is prevented by splitting validation by engine unit_number and fitting
the scaler exclusively on training engine records.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from app.core.config import BACKEND_DIR
from app.ml.preprocessing import nasa_cmapss

MODEL_DIR = BACKEND_DIR / "trained_models" / "rul"


def _build_sequences(df: pd.DataFrame, feature_cols: list[str], seq_len: int, target_col: str | None = None):
    xs, ys = [], []
    for _, grp in df.sort_values(["unit_number", "time_in_cycles"]).groupby("unit_number"):
        arr = grp[feature_cols].to_numpy(dtype=np.float32)
        if len(arr) < seq_len:
            continue
        if target_col:
            tgt = grp[target_col].to_numpy(dtype=np.float32)
            for end in range(seq_len, len(arr) + 1):
                xs.append(arr[end - seq_len:end])
                ys.append(tgt[end - 1])
        else:
            xs.append(arr[-seq_len:])
    return np.asarray(xs, dtype=np.float32), (np.asarray(ys, dtype=np.float32) if target_col else None)


def _pad_or_take_last(arr: np.ndarray, seq_len: int) -> np.ndarray:
    if len(arr) >= seq_len:
        return arr[-seq_len:]
    pad = np.repeat(arr[:1], seq_len - len(arr), axis=0)
    return np.vstack([pad, arr])


def train_rul_model(
    subset: str = "FD001",
    sequence_length: int = 30,
    rul_cap: int = 125,
    epochs: int = 20,
    batch_size: int = 64,
    random_state: int = 42,
) -> dict:
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed in the active Python environment. "
            "Install it with: pip install tensorflow==2.20.0 (inside your venv) and retry RUL training."
        ) from exc

    train_path = nasa_cmapss.PROCESSED_DIR / f"train_{subset}_clean.csv"
    test_path = nasa_cmapss.PROCESSED_DIR / f"test_{subset}_clean.csv"
    rul_path = nasa_cmapss.PROCESSED_DIR / f"rul_{subset}.json"
    meta_path = nasa_cmapss.PROCESSED_DIR / f"metadata_{subset}.json"

    if not (train_path.exists() and test_path.exists() and rul_path.exists() and meta_path.exists()):
        nasa_cmapss.preprocess_cmapss(subset=subset, rul_cap=rul_cap)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    rul_true_all = np.asarray(json.loads(rul_path.read_text(encoding="utf-8")), dtype=np.float32)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["selected_features"]

    # Split engines 85/15 by unit_number to avoid sequence leakage across train/val.
    rng = np.random.default_rng(random_state)
    units = sorted(train_df["unit_number"].unique().tolist())
    rng.shuffle(units)
    val_count = max(1, int(len(units) * 0.15))
    val_units = set(units[:val_count])
    tr_df = train_df[~train_df["unit_number"].isin(val_units)].copy()
    va_df = train_df[train_df["unit_number"].isin(val_units)].copy()

    scaler = StandardScaler()
    tr_df[feature_cols] = scaler.fit_transform(tr_df[feature_cols].to_numpy(dtype=np.float64))
    va_df[feature_cols] = scaler.transform(va_df[feature_cols].to_numpy(dtype=np.float64))
    test_df_s = test_df.copy()
    test_df_s[feature_cols] = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))

    X_train, y_train = _build_sequences(tr_df, feature_cols, sequence_length, "rul_cycles")
    X_val, y_val = _build_sequences(va_df, feature_cols, sequence_length, "rul_cycles")

    # Build one final-window sequence per test engine (padding only if shorter than seq_len).
    X_test_list, y_test_list, test_unit_ids = [], [], []
    for idx, (uid, grp) in enumerate(test_df_s.sort_values(["unit_number", "time_in_cycles"]).groupby("unit_number")):
        if idx >= len(rul_true_all):
            break
        arr = grp[feature_cols].to_numpy(dtype=np.float32)
        X_test_list.append(_pad_or_take_last(arr, sequence_length))
        y_test_list.append(float(rul_true_all[idx]))
        test_unit_ids.append(int(uid))
    X_test = np.asarray(X_test_list, dtype=np.float32)
    y_test = np.asarray(y_test_list, dtype=np.float32)

    if len(X_train) < 32 or len(X_test) == 0:
        raise ValueError("Insufficient C-MAPSS sequences generated. Check dataset files and sequence_length.")

    tf.keras.utils.set_random_seed(random_state)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(sequence_length, len(feature_cols))),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    y_pred_test = np.clip(model.predict(X_test, verbose=0).reshape(-1), 0.0, float(rul_cap))
    y_test_clipped = np.clip(y_test, 0.0, float(rul_cap))
    mae_cycles = float(mean_absolute_error(y_test_clipped, y_pred_test))
    rmse_cycles = float(np.sqrt(mean_squared_error(y_test_clipped, y_pred_test)))
    mae_raw = float(mean_absolute_error(y_test, y_pred_test))
    rmse_raw = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "rul_lstm.keras"
    scaler_path = MODEL_DIR / "scaler.joblib"
    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    config = {
        "subset": subset,
        "sequence_length": int(sequence_length),
        "rul_cap_cycles": int(rul_cap),
        "rul_unit": "cycles",
        "feature_columns": feature_cols,
        "model_path": str(model_path.relative_to(MODEL_DIR)),
        "scaler_path": str(scaler_path.relative_to(MODEL_DIR)),
    }
    (MODEL_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Save sample test predictions vs actual RUL (in cycles) for dashboard verification chart.
    engine_eval = [
        {"unit_number": uid, "actual_rul_cycles": round(float(yt), 1), "predicted_rul_cycles": round(float(yp), 1)}
        for uid, yt, yp in list(zip(test_unit_ids, y_test.tolist(), y_pred_test.tolist()))[:100]
    ]

    summary = {
        "task": "rul",
        "model_name": "LSTM",
        "dataset_key": "NASA_CMAPSS",
        "dataset_source": subset,
        "rul_unit": "cycles",
        "rul_cap_cycles": int(rul_cap),
        "sequence_length": int(sequence_length),
        "feature_count": int(len(feature_cols)),
        "train_sequences": int(len(X_train)),
        "val_sequences": int(len(X_val)),
        "test_engines": int(len(X_test)),
        "epochs_completed": int(len(history.history["loss"])),
        "mae_cycles": mae_cycles,
        "rmse_cycles": rmse_cycles,
        "mae_cycles_uncapped": mae_raw,
        "rmse_cycles_uncapped": rmse_raw,
        "target_definition": f"min(max_cycle - time_in_cycles, {rul_cap}) cycles",
        "test_predictions": engine_eval,
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
