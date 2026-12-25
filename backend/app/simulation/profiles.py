"""Machine profiles. Edit values here to add or tune a machine type.

Each sensor: (nominal value at 70 % load, normal noise/spread used for scaling).
All values are SIMULATED and are not manufacturer limits.
"""
SENSORS = ["temperature", "vibration", "pressure", "rpm"]
UNITS = {"temperature": "°C", "vibration": "mm/s", "pressure": "bar", "rpm": "RPM", "load": "%"}

PROFILES = {
    "pump":       {"temperature": (62, 2.0), "vibration": (2.2, 0.25), "pressure": (6.0, 0.20), "rpm": (1450, 15)},
    "compressor": {"temperature": (75, 2.5), "vibration": (2.8, 0.30), "pressure": (8.0, 0.25), "rpm": (2950, 30)},
    "motor":      {"temperature": (68, 2.0), "vibration": (1.8, 0.20), "pressure": (4.0, 0.15), "rpm": (1480, 15)},
    "spindle":    {"temperature": (55, 1.8), "vibration": (1.2, 0.15), "pressure": (5.5, 0.18), "rpm": (8000, 70)},
    "fan":        {"temperature": (48, 1.8), "vibration": (2.5, 0.28), "pressure": (2.0, 0.10), "rpm": (960, 12)},
}

# How each sensor responds to load (per +30 % load, in units of spread)
LOAD_GAIN = {"temperature": 2.0, "vibration": 0.8, "pressure": 0.8, "rpm": -0.8}

# Operating patterns: mean load % and variation
MODES = {"normal": (70, 4), "high_load": (88, 4), "light": (45, 4), "cyclic": (68, 3)}


def expected(profile: str, sensor: str, load: float) -> float:
    nominal, spread = PROFILES[profile][sensor]
    return nominal + LOAD_GAIN[sensor] * spread * (load - 70) / 30


def zmatrix(profile: str, history: list[dict]):
    """Return standardized (N, 4) deviation matrix relative to expected machine profile."""
    import numpy as np
    rows = []
    for r in history:
        load = float(r.get("load", 70.0))
        row = []
        for s in SENSORS:
            _, spread = PROFILES[profile][s]
            row.append((float(r[s]) - expected(profile, s, load)) / max(spread, 1e-6))
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)
