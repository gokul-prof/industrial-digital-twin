"""History queries, dashboard aggregates, and PDF/CSV maintenance reports."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from sqlalchemy import func, select

from app.models.tables import (AlertRecord, AnomalyRecord, FailurePrediction, Machine,
                               MachineHealth, MaintenanceHistory, MaintenanceRecommendation,
                               ModelTrainingHistory, RulPrediction, SensorReading)
from app.simulation.profiles import SENSORS, UNITS

DATASETS = {
    "sensors": SensorReading,
    "failure": FailurePrediction,
    "anomaly": AnomalyRecord,
    "rul": RulPrediction,
    "health": MachineHealth,
    "maintenance": MaintenanceHistory,
    "recommendations": MaintenanceRecommendation,
    "alerts": AlertRecord,
    "training": ModelTrainingHistory,
}
ACTIVE_STATES = ["open", "clearing1", "clearing2"]


def naive_utc(d: datetime | None) -> datetime | None:
    if d and d.tzinfo:
        return d.astimezone(timezone.utc).replace(tzinfo=None)
    return d


def serialize(row) -> dict:
    out = {}
    for col in row.__table__.columns:
        value = getattr(row, col.name)
        out[col.name] = value.isoformat() + "Z" if isinstance(value, datetime) else value
    return out


def history(db, model, machine_id=None, start=None, end=None, limit=200) -> list[dict]:
    """Return newest records first."""
    q = select(model)
    time_col = getattr(model, "created_at", None) or getattr(model, "started_at", None)
    if machine_id is not None and hasattr(model, "machine_id"):
        q = q.where(model.machine_id == machine_id)
    if start and time_col is not None:
        q = q.where(time_col >= naive_utc(start))
    if end and time_col is not None:
        q = q.where(time_col <= naive_utc(end))
    if time_col is not None:
        q = q.order_by(time_col.desc(), model.id.desc())
    else:
        q = q.order_by(model.id.desc())
    return [serialize(r) for r in db.scalars(q.limit(limit))]


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # Neutralize spreadsheet formula injection.
            cleaned = {}
            for k, v in row.items():
                if isinstance(v, (dict, list)):
                    cleaned[k] = str(v)
                elif isinstance(v, str) and v[:1] in "=+-@":
                    cleaned[k] = "'" + v
                else:
                    cleaned[k] = v
            writer.writerow(cleaned)
    return buf.getvalue()


def report(db, machine: Machine, start=None, end=None) -> dict:
    def where(model):
        cond = [model.machine_id == machine.id]
        if start:
            cond.append(model.created_at >= naive_utc(start))
        if end:
            cond.append(model.created_at <= naive_utc(end))
        return cond

    def latest(model):
        row = db.scalar(select(model).where(*where(model)).order_by(model.id.desc()).limit(1))
        return serialize(row) if row else None

    cols = [f(getattr(SensorReading, s)) for s in [*SENSORS, "load"] for f in (func.min, func.avg, func.max)]
    first, last, count, *stats = db.execute(select(
        func.min(SensorReading.created_at), func.max(SensorReading.created_at),
        func.count(SensorReading.id), *cols).where(*where(SensorReading))).one()
    sensors = [
        {"sensor": s, "unit": UNITS[s], "min": stats[i * 3], "avg": stats[i * 3 + 1], "max": stats[i * 3 + 2]}
        for i, s in enumerate([*SENSORS, "load"])
    ]
    avg_p, max_p = db.execute(select(
        func.avg(FailurePrediction.probability), func.max(FailurePrediction.probability)
    ).where(*where(FailurePrediction))).one()
    anomalies = db.execute(select(AnomalyRecord.parameter, func.count()).where(
        *where(AnomalyRecord), AnomalyRecord.is_anomaly.is_(True)
    ).group_by(AnomalyRecord.parameter)).all()
    recs = db.scalars(select(MaintenanceRecommendation).where(
        MaintenanceRecommendation.machine_id == machine.id,
        MaintenanceRecommendation.state.in_(ACTIVE_STATES),
    )).all()
    alerts = db.scalars(select(AlertRecord).where(
        AlertRecord.machine_id == machine.id, AlertRecord.resolved.is_(False)
    )).all()
    return {
        "machine": serialize(machine),
        "period": {
            "from": first.isoformat() + "Z" if first else None,
            "to": last.isoformat() + "Z" if last else None,
            "readings": count,
        },
        "sensors": sensors,
        "health": latest(MachineHealth),
        "failure": latest(FailurePrediction),
        "failure_summary": {"average": avg_p, "maximum": max_p},
        "anomalies": {"total": sum(n for _, n in anomalies), "by_parameter": dict(anomalies)},
        "rul": latest(RulPrediction),
        "recommendations": [serialize(r) for r in recs],
        "active_alerts": [serialize(a) for a in alerts],
        "disclaimer": (
            "Virtual machine telemetry is SIMULATED. ML failure, anomaly, and RUL records come strictly "
            "from models trained on user-provided AI4I 2020, NASA IMS, and NASA C-MAPSS datasets."
        ),
    }


def report_rows(r: dict) -> list[dict]:
    rows = []

    def add(section, item, value):
        rows.append({"section": section, "item": item, "value": value})

    for k in ("code", "name", "profile", "location"):
        add("Machine", k, r["machine"][k])
    for k, v in r["period"].items():
        add("Period (UTC)", k, v)
    for s in r["sensors"]:
        for k in ("min", "avg", "max"):
            add("Sensors (Simulated)", f"{s['sensor']} {k} ({s['unit']})", None if s[k] is None else round(s[k], 2))
    if r["health"]:
        add("Health (Rule-Based)", "score", r["health"]["score"])
        add("Health (Rule-Based)", "category", r["health"]["category"])
    if r["failure"]:
        add("Failure Prediction (AI4I)", "latest probability", round(r["failure"]["probability"], 4))
        add("Failure Prediction (AI4I)", "maximum probability",
            None if r["failure_summary"]["maximum"] is None else round(r["failure_summary"]["maximum"], 4))
        add("Failure Prediction (AI4I)", "risk", r["failure"]["risk"])
        add("Failure Prediction (AI4I)", "model / source", f"{r['failure']['model_name']} ({r['failure']['dataset_source']})")
    add("Anomalies (NASA IMS)", "total", r["anomalies"]["total"])
    for k, v in r["anomalies"]["by_parameter"].items():
        add("Anomalies (NASA IMS)", k, v)
    if r["rul"]:
        add("RUL (NASA C-MAPSS)", "estimate", f"{round(r['rul']['rul_value'], 1)} {r['rul']['rul_unit']}")
        add("RUL (NASA C-MAPSS)", "model / source", f"{r['rul']['model_name']} ({r['rul']['dataset_source']})")
    for a in r["active_alerts"]:
        add("Active Alert", f"{a['severity']} {a['category']}", a["issue"])
    for x in r["recommendations"]:
        add("Recommendation", f"{x['priority']} {x['issue']}", f"{x['action']} ({x['timeframe']})")
    add("Note", "data", r["disclaimer"])
    return rows


def report_pdf(r: dict) -> bytes:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, title=f"Maintenance report {r['machine']['code']}")
    story = [
        Paragraph("Industrial Digital Twin: Maintenance Report", styles["Title"]),
        Paragraph(escape(r["disclaimer"]), styles["Italic"]),
    ]
    sections: dict[str, list] = {}
    for row in report_rows(r)[:-1]:
        sections.setdefault(row["section"], []).append(
            [Paragraph(escape(str(row["item"])), styles["BodyText"]),
             Paragraph(escape(str(row["value"])), styles["BodyText"])]
        )
    for name, data in sections.items():
        table = Table(data, colWidths=[220, 230])
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story += [Spacer(1, 8), Paragraph(name, styles["Heading2"]), table]
    doc.build(story)
    return buf.getvalue()
