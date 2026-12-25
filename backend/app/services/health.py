"""Configurable rule-based machine health score, alerts, and maintenance recommendations.

Note: This health score is a transparent weighted calculation over simulated/observed
operating parameters — it is NOT an ML model prediction.
"""
from __future__ import annotations

import numpy as np

from app.simulation.profiles import SENSORS, expected, zmatrix

DEFAULTS = {
    "weights": {"sensors": 0.55, "trend": 0.25, "load": 0.20},
    "categories": {"excellent": 85, "good": 70, "warning": 45},
    "risk": {"warning": 0.30, "critical": 0.70},
}


def clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _zmat(profile: str, history: list[dict]) -> np.ndarray:
    """Compute standardized deviations from expected machine profile."""
    return zmatrix(profile, history)


def sensor_status(profile: str, history: list[dict]) -> dict:
    recent = history[-6:]
    z = np.abs(_zmat(profile, recent)).mean(0)
    out = {s: "Critical" if v >= 6 else "Warning" if v >= 3 else "Normal"
           for s, v in zip(SENSORS, z)}
    load = float(np.mean([r["load"] for r in recent]))
    out["load"] = "Critical" if load >= 97 else "Warning" if load >= 85 else "Normal"
    return out


def evaluate(profile: str, history: list[dict], cfg: dict) -> dict:
    z = np.abs(_zmat(profile, history))
    recent = float(z[-12:].mean(0).max())
    older = float(z[:12].mean(0).max()) if len(z) >= 24 else recent
    avg_load = float(np.mean([r["load"] for r in history[-6:]]))

    parts = {
        "sensors": clip01(1.0 - (recent - 1.5) / 7.5),
        "trend": clip01(1.0 - max(0.0, recent - older) / 4.0),
        "load": clip01(1.0 - max(0.0, avg_load - 75.0) / 30.0),
    }
    w = cfg["weights"]
    w_sum = sum(w.get(k, 0.0) for k in parts) or 1.0
    score = 100.0 * sum(parts[k] * w.get(k, 0.0) for k in parts) / w_sum

    c = cfg["categories"]
    category = (
        "Excellent" if score >= c["excellent"]
        else "Good" if score >= c["good"]
        else "Warning" if score >= c["warning"]
        else "Critical"
    )
    status = "Healthy" if category in ("Excellent", "Good") else category
    explanation = (
        f"Rule-based score: sensors {round(parts['sensors']*100,1)}% (w={w.get('sensors',0)}), "
        f"trend {round(parts['trend']*100,1)}% (w={w.get('trend',0)}), "
        f"load {round(parts['load']*100,1)}% (w={w.get('load',0)}). "
        "Derived from operating deviations (not an ML prediction)."
    )
    return {
        "score": round(score, 1),
        "category": category,
        "status": status,
        "components": {k: round(v * 100, 1) for k, v in parts.items()},
        "sensor_status": sensor_status(profile, history),
        "explanation": explanation,
        "data_source": "simulated",
    }


def recommendations_and_alerts(health: dict, history: list[dict], profile: str) -> tuple[list[dict], list[dict]]:
    """Generate rule-based maintenance recommendations and alerts from current machine state."""
    recs: list[dict] = []
    alerts: list[dict] = []

    def add(key, category, issue, risk, action, priority, timeframe):
        recs.append(dict(
            rule_key=key, issue=issue, risk=risk, action=action,
            priority=priority, timeframe=timeframe,
        ))
        if risk in ("Warning", "Critical"):
            alerts.append(dict(
                dedup_key=key, category=category, severity=risk,
                issue=issue, action=action,
            ))

    z = _zmat(profile, history[-6:]).mean(0)
    latest = history[-1]
    checks = [
        ("temperature", "Temperature Warning", "High temperature", "Inspect cooling system", z[0] >= 3, z[0] >= 6),
        ("vibration", "Vibration Warning", "Elevated vibration", "Inspect motor bearings and check alignment", z[1] >= 3, z[1] >= 6),
        ("pressure", "Pressure Abnormality", "Abnormal pressure", "Verify operating pressure, seals and valves", abs(z[2]) >= 3, abs(z[2]) >= 6),
        ("rpm", "RPM Abnormality", "Unstable or low RPM", "Check drive coupling and speed controller", abs(z[3]) >= 3, abs(z[3]) >= 6),
    ]
    for sensor, cat, title, action, warn_hit, crit_hit in checks:
        if warn_hit:
            value = latest[sensor]
            normal = expected(profile, sensor, latest["load"])
            sev = "Critical" if crit_hit else "Warning"
            add(
                f"sensor_{sensor}", cat,
                f"{title}: {value:.1f} (expected {normal:.1f})",
                sev, action, "P1" if crit_hit else "P3",
                "Within 24 hours" if crit_hit else "Within 1 week",
            )

    if health["category"] == "Critical" and not any(r["priority"] == "P1" for r in recs):
        add(
            "health_critical", "Failure Risk",
            f"Overall health score dropped to {health['score']}",
            "Critical", "Perform comprehensive machine inspection", "P1", "Immediately",
        )
    elif health["category"] == "Warning" and not recs:
        add(
            "health_warning", "Failure Risk",
            f"Overall health score at {health['score']}",
            "Warning", "Schedule preventive maintenance inspection", "P2", "Within 72 hours",
        )
    return recs, alerts
