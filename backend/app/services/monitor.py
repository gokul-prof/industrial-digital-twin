"""Simulation loop: virtual sensors -> rule-based health/alerts -> MySQL -> WebSocket.

Real-dataset ML models (AI4I, NASA IMS, NASA C-MAPSS) are intentionally NOT fed unrelated
simulated plant readings; their cross-domain live status is reported as 'unavailable'.
"""
from __future__ import annotations

import asyncio
import copy
import logging
import threading
from collections import deque
from datetime import timedelta

from fastapi import WebSocket
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.database.session import SessionLocal
from app.ml.prediction.predictor import models as model_registry
from app.models.tables import (AlertRecord, AppSetting, Machine, MachineHealth,
                               MaintenanceHistory, MaintenanceRecommendation,
                               SensorReading, utcnow)
from app.services import health as health_service
from app.simulation.engine import MachineSim
from app.simulation.profiles import SENSORS

log = logging.getLogger("monitor")
WINDOW_LEN = 30
READING_KEYS = [*SENSORS, "load", "mode", "status"]
SIM_TELEMETRY = [
    AlertRecord, MaintenanceHistory, MaintenanceRecommendation,
    SensorReading, MachineHealth,
]


class Monitor:
    def __init__(self):
        s = get_settings()
        self.interval = s.sim_interval_seconds
        self.hours_per_tick = s.sim_hours_per_tick
        self.running = False
        self.config = copy.deepcopy(health_service.DEFAULTS)
        self.models = model_registry
        self.sims: dict[int, MachineSim] = {}
        self.history: dict[int, deque] = {}
        self.latest: dict[int, dict] = {}
        self.clients: set[WebSocket] = set()
        self.lock = threading.RLock()
        self.task = None

    def load(self):
        self.models.reload()
        with SessionLocal() as db:
            saved = db.get(AppSetting, "config")
            if saved and isinstance(saved.value, dict):
                value = saved.value
                self.interval = value.get("interval", self.interval)
                self.hours_per_tick = value.get("hours_per_tick", self.hours_per_tick)
                h = value.get("health", {})
                if set(h.get("weights", {}).keys()) == {"sensors", "trend", "load"}:
                    self.config = h
            for m in db.scalars(select(Machine)):
                self.register(db, m)
            db.commit()

    def register(self, db, m: Machine):
        with self.lock:
            sim = MachineSim(m.profile, m.age_hours, m.life_hours)
            self.sims[m.id] = sim
            self.history[m.id] = deque(maxlen=WINDOW_LEN)
            rows = db.scalars(
                select(SensorReading).where(SensorReading.machine_id == m.id)
                .order_by(SensorReading.id.desc()).limit(WINDOW_LEN)
            ).all()
            if rows:
                for r in reversed(rows):
                    self.history[m.id].append({k: getattr(r, k) for k in READING_KEYS})
                self.process(db, m, self.history[m.id][-1], utcnow(), store_reading=False)
            else:
                self.backfill(db, m)

    def backfill(self, db, m: Machine):
        sim = self.sims[m.id]
        sim.age = max(0.0, m.age_hours - WINDOW_LEN * self.hours_per_tick)
        now = utcnow()
        for i in range(WINDOW_LEN):
            when = now - timedelta(seconds=self.interval * (WINDOW_LEN - 1 - i))
            self.process(db, m, sim.step(self.hours_per_tick), when)
        m.age_hours = sim.age

    def remove(self, machine_id: int):
        with self.lock:
            for store in (self.sims, self.history, self.latest):
                store.pop(machine_id, None)

    def process(self, db, m: Machine, reading: dict, when, store_reading=True):
        mid = m.id
        sim, hist = self.sims[mid], self.history[mid]
        reading = {k: reading[k] for k in READING_KEYS}
        if store_reading:
            hist.append(reading)
            db.add(SensorReading(
                machine_id=mid, created_at=when, is_simulated=True, data_source="simulated", **reading
            ))
        window = list(hist)
        hp = health_service.evaluate(sim.profile, window, self.config)
        db.add(MachineHealth(machine_id=mid, created_at=when, **hp))

        if len(window) >= 12:
            recs, alerts = health_service.recommendations_and_alerts(hp, window, sim.profile)
            self.sync_recommendations(db, mid, recs, when)
            self.sync_alerts(db, m, alerts, when)

        self.latest[mid] = {
            "machine_id": mid,
            "code": m.code,
            "name": m.name,
            "profile": m.profile,
            "timestamp": when.isoformat() + "Z",
            "reading": reading,
            "health": hp,
            "failure": {
                "status": "unavailable",
                "reason": "Simulated plant readings are not mapped directly to AI4I 2020 features. Run AI4I prediction from the Failure Prediction page.",
            },
            "anomaly": {
                "status": "unavailable",
                "reason": "Simulated readings are not mapped to NASA IMS vibration signals. Run IMS analysis from the Anomaly Detection page.",
            },
            "rul": {
                "status": "unavailable",
                "rul_unit": "cycles",
                "reason": "Simulated readings are not mapped to NASA C-MAPSS turbofan sensors. Run LSTM RUL from the RUL Prediction page.",
            },
            "simulated": True,
            "data_source": "simulated",
        }

    def sync_recommendations(self, db, mid, wanted, when):
        db.flush()
        active = {
            r.rule_key: r for r in db.scalars(select(MaintenanceRecommendation).where(
                MaintenanceRecommendation.machine_id == mid,
                MaintenanceRecommendation.state.in_(["open", "clearing1", "clearing2"]),
            ))
        }
        for rec in wanted:
            row = active.pop(rec["rule_key"], None)
            if row:
                for k, v in rec.items():
                    setattr(row, k, v)
                row.state = "open"
            else:
                db.add(MaintenanceRecommendation(machine_id=mid, created_at=when, **rec))
        for row in active.values():
            row.state = {"open": "clearing1", "clearing1": "clearing2"}.get(row.state, "resolved")

    def sync_alerts(self, db, m: Machine, wanted: list[dict], when):
        active = {
            a.dedup_key: a for a in db.scalars(select(AlertRecord).where(
                AlertRecord.machine_id == m.id,
                AlertRecord.resolved.is_(False),
            ))
        }
        for item in wanted:
            existing = active.pop(item["dedup_key"], None)
            if existing:
                existing.severity = item["severity"]
                existing.issue = item["issue"]
                existing.action = item["action"]
                existing.updated_at = when
            else:
                db.add(AlertRecord(
                    machine_id=m.id,
                    machine_label=m.code,
                    category=item["category"],
                    severity=item["severity"],
                    issue=item["issue"],
                    action=item["action"],
                    dedup_key=item["dedup_key"],
                    created_at=when,
                    updated_at=when,
                ))
        for old in active.values():
            old.resolved = True
            old.updated_at = when

    def tick(self):
        with self.lock, SessionLocal() as db:
            now = utcnow()
            for m in db.scalars(select(Machine)).all():
                if m.id not in self.sims:
                    continue
                sim = self.sims[m.id]
                if sim.failed:
                    if m.id in self.latest:
                        self.latest[m.id]["reading"]["status"] = "Failed"
                    continue
                self.process(db, m, sim.step(self.hours_per_tick), now)
                m.age_hours = sim.age
            db.commit()

    async def loop(self):
        while True:
            try:
                if self.running:
                    await asyncio.to_thread(self.tick)
                    await self.broadcast()
            except Exception:
                log.exception("Simulation tick failed")
            await asyncio.sleep(self.interval)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "running": self.running,
                "data_source": "simulated",
                "models_status": self.models.status(),
                "machines": copy.deepcopy(list(self.latest.values())),
            }

    async def broadcast(self):
        data = self.snapshot()
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_json(data), 5)
            except Exception:
                self.clients.discard(ws)

    def reset(self):
        from app.database.init_db import DEMO_MACHINES
        start = {c: (a, life) for c, _, _, a, life in DEMO_MACHINES}
        with self.lock, SessionLocal() as db:
            for table in SIM_TELEMETRY:
                db.execute(delete(table))
            self.latest.clear()
            for m in db.scalars(select(Machine)).all():
                m.age_hours, m.life_hours = start.get(m.code, (0, m.life_hours))
                self.register(db, m)
            db.commit()

    def service_machine(self, db, m: Machine):
        with self.lock:
            m.age_hours = m.life_hours * 0.1
            self.sims[m.id] = MachineSim(m.profile, m.age_hours, m.life_hours)
            self.history[m.id].clear()
            self.backfill(db, m)


monitor = Monitor()




