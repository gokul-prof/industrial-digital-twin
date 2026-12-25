"""Feature engineering shared by training and live inference (avoids train/serve skew).

Readings are converted to z-scores against the machine profile at the current load,
so one model serves every machine type.
"""
import numpy as np

from app.simulation.profiles import PROFILES, SENSORS, expected

SEQ_LEN = 40       # history window used by the LSTM
STAT_WINDOW = 12   # window used by the classifier
RUL_CAP = 400.0    # hours; degradation is not observable earlier than this
HORIZON = 48.0     # classifier target: failure within this many simulated hours


def zscores(profile: str, reading: dict) -> list[float]:
    return [(reading[s] - expected(profile, s, reading["load"])) / PROFILES[profile][s][1]
            for s in SENSORS]


def zmatrix(profile: str, history: list[dict]) -> np.ndarray:
    return np.array([zscores(profile, r) for r in history], dtype=np.float32)


def anomaly_features(z: np.ndarray) -> np.ndarray:
    """Per-sensor z-scores plus magnitude terms so single-sensor spikes isolate quickly."""
    z = np.atleast_2d(z)
    a = np.abs(z)
    return np.column_stack([z, a.max(1), np.sqrt((z ** 2).sum(1))])


def window_features(z: np.ndarray, loads: np.ndarray) -> np.ndarray:
    w = z[-STAT_WINDOW:]
    return np.concatenate([z[-1], w.mean(0), w.std(0), w[-4:].mean(0) - w[:4].mean(0),
                           [loads[-STAT_WINDOW:].mean() / 100]])


FEATURE_NAMES = [f"{s}_{kind}" for kind in ("z", "mean", "std", "delta") for s in SENSORS] + ["load_mean"]


def pad_window(z: np.ndarray, length: int = SEQ_LEN) -> np.ndarray:
    z = z[-length:]
    if len(z) < length:
        z = np.vstack([np.repeat(z[:1], length - len(z), axis=0), z])
    return z
