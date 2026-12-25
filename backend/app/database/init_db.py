"""Create the database, tables, admin user, dataset registry, and demo virtual machines.

    python -m app.database.init_db
"""
from sqlalchemy import create_engine, select, text

from app.core.config import BACKEND_DIR, get_settings
from app.core.security import hash_password
from app.database.session import Base, SessionLocal, engine
from app.models.tables import DatasetRecord, Machine, User

# code, name, profile, age (sim hours), total life -> gives a fleet in mixed condition
DEMO_MACHINES = [
    ("PMP-101", "Coolant Pump", "pump", 80, 900),
    ("CMP-201", "Air Compressor", "compressor", 520, 850),
    ("MTR-301", "Conveyor Motor", "motor", 250, 1000),
    ("CNC-401", "CNC Spindle", "spindle", 640, 760),
    ("FAN-501", "Exhaust Fan", "fan", 40, 1100),
]

DATASET_SPECS = [
    ("AI4I", "UCI AI4I 2020 Predictive Maintenance", "Machine Failure Prediction",
     str(BACKEND_DIR / "datasets" / "AI4I")),
    ("NASA_IMS", "NASA IMS Bearing Dataset", "Bearing Vibration & Anomaly Detection",
     str(BACKEND_DIR / "datasets" / "NASA_IMS")),
    ("NASA_CMAPSS", "NASA C-MAPSS Turbofan Dataset", "Remaining Useful Life (RUL)",
     str(BACKEND_DIR / "datasets" / "NASA_CMAPSS")),
]


def init_db() -> None:
    s = get_settings()
    if s.db_url().get_backend_name() == "mysql":
        server = create_engine(s.db_url(with_db=False))
        with server.begin() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{s.db_name}` CHARACTER SET utf8mb4"))
        server.dispose()
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if not db.scalar(select(User).where(User.username == s.admin_username)):
            db.add(User(username=s.admin_username, password_hash=hash_password(s.admin_password), role="admin"))
        if not db.scalar(select(Machine.id).limit(1)):
            db.add_all(Machine(code=c, name=n, profile=p, age_hours=a, life_hours=life)
                       for c, n, p, a, life in DEMO_MACHINES)
        for key, name, category, folder in DATASET_SPECS:
            if not db.scalar(select(DatasetRecord.id).where(DatasetRecord.dataset_key == key)):
                db.add(DatasetRecord(dataset_key=key, name=name, category=category, folder_path=folder))
        db.commit()


if __name__ == "__main__":
    init_db()
    print("Database ready.")
