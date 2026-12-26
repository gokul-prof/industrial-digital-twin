
"""Settings loaded from environment variables / backend/.env."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        extra="ignore"
    )

    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str
    db_password: str
    db_name: str = Field(
        "industrial_twin",
        pattern=r"^[A-Za-z0-9_]+$"
    )

    secret_key: str = Field(min_length=32)
    token_minutes: int = 480
    admin_username: str = "admin"
    admin_password: str = Field(min_length=8)

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    sim_interval_seconds: float = 2.0
    sim_hours_per_tick: float = 0.5
    sim_autostart: bool = True

    def db_url(self, with_db: bool = True) -> URL:
        return URL.create(
            "mysql+pymysql",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name if with_db else None,
            query={
                "charset": "utf8mb4",
                "ssl_verify_cert": "true",
                "ssl_verify_identity": "true",
            },
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
