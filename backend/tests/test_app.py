"""Run from backend/:  pytest -q
Uses a separate '<DB_NAME>_test' database (your DB user needs rights on it)."""
import os

from dotenv import dotenv_values

_env = dotenv_values(os.path.join(os.path.dirname(__file__), "..", ".env"))
os.environ["DB_NAME"] = (os.getenv("DB_NAME") or _env.get("DB_NAME") or "industrial_twin") + "_test"
os.environ["SIM_AUTOSTART"] = "false"

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.services.monitor import monitor
from app.simulation.engine import MachineSim


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        s = get_settings()
        r = c.post("/api/auth/login", json={"username": s.admin_username, "password": s.admin_password})
        c.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        c.post("/api/simulation/reset")
        yield c


def test_requires_auth(client):
    assert client.get("/api/machines", headers={"Authorization": "Bearer bad"}).status_code == 401


def test_tick_and_endpoints(client):
    for _ in range(3):
        monitor.tick()
    assert client.get("/api/dashboard/summary").json()["total"] >= 5
    for path in ["sensors/live", "sensors/history", "predictions/history", "anomaly/history",
                 "rul/history", "health/" + str(next(iter(monitor.sims))),
                 "maintenance/recommendations", "models/metrics", "settings", "history/health"]:
        assert client.get(f"/api/{path}").status_code == 200, path
    mid = next(iter(monitor.sims))
    for path in ["predictions/failure", "anomaly/detect", "rul/predict"]:
        assert client.post(f"/api/{path}", json={"machine_id": mid}).status_code == 200, path
    for fmt in ["json", "csv", "pdf"]:
        assert client.get(f"/api/reports?machine_id={mid}&format={fmt}").status_code == 200


def test_models_react_to_degradation(client):
    def run(age):
        sim = MachineSim("pump", age, 800, seed=1, fault_rate=0)
        h = [sim.step(0.5) for _ in range(40)]
        return (monitor.models.predict_failure("pump", h)["probability"],
                monitor.models.predict_rul("pump", h)["rul_hours"])

    healthy, worn = run(50), run(765)
    assert healthy[0] < 0.1 < 0.6 < worn[0]
    assert worn[1] < 80 < 250 < healthy[1]


def test_validation_and_crud(client):
    assert client.post("/api/machines", json={"code": "x y", "name": "a", "profile": "z"}).status_code == 422
    r = client.post("/api/machines", json={"code": "TST-1", "name": "Test pump", "profile": "pump"})
    assert r.status_code == 201
    mid = r.json()["id"]
    assert client.post(f"/api/maintenance/{mid}/complete").status_code == 200
    assert client.delete(f"/api/machines/{mid}").status_code == 204


def test_websocket(client):
    token = client.headers["Authorization"].split()[1]
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(token)
        assert ws.receive_json()["machines"]
