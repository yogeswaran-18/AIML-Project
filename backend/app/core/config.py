"""Application configuration management."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field


REPO_ROOT = Path(__file__).resolve().parents[3]


def ensure_repo_root_on_path() -> Path:
    """Ensure the repository root is on sys.path so existing ML modules import cleanly."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return REPO_ROOT


class Settings(BaseModel):
    """Runtime settings loaded from environment variables with safe defaults."""

    app_name: str = "AI Autonomous Driving Prototype API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api"

    host: str = Field(default_factory=lambda: os.getenv("BACKEND_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.getenv("BACKEND_PORT", "8000")), ge=1, le=65535)
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    cors_origins: List[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if origin.strip()
        ]
    )

    repo_root: Path = Field(default=REPO_ROOT)
    logs_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("LOGS_DIR", str(REPO_ROOT / "logs")))
    )
    training_db_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "TRAINING_DB_PATH",
                str(
                    Path(os.getenv("LOGS_DIR", str(REPO_ROOT / "logs")))
                    / "training_history.db"
                ),
            )
        )
    )
    checkpoints_dir: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CHECKPOINTS_DIR", str(REPO_ROOT / "checkpoints"))
        )
    )
    model_weights_path: str | None = Field(
        default_factory=lambda: os.getenv("MODEL_WEIGHTS_PATH") or None
    )

    carla_host: str = Field(default_factory=lambda: os.getenv("CARLA_HOST", "127.0.0.1"))
    carla_port: int = Field(default_factory=lambda: int(os.getenv("CARLA_PORT", "2000")), ge=1, le=65535)
    carla_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("CARLA_TIMEOUT_SEC", "2.0")), gt=0.0
    )
    carla_map: str = Field(default_factory=lambda: os.getenv("CARLA_MAP", "Town01"))
    carla_vehicle_filter: str = Field(
        default_factory=lambda: os.getenv("CARLA_VEHICLE_FILTER", "vehicle.tesla.model3")
    )
    carla_synchronous_mode: bool = Field(
        default_factory=lambda: os.getenv("CARLA_SYNC_MODE", "true").lower()
        not in ("0", "false", "no")
    )
    carla_fixed_delta_seconds: float = Field(
        default_factory=lambda: float(os.getenv("CARLA_FIXED_DELTA_SECONDS", "0.05")), gt=0.0, le=1.0
    )

    default_sim_mode: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_SIM_MODE", "local_fallback")
    )
    sim_step_interval_sec: float = Field(
        default_factory=lambda: float(os.getenv("SIM_STEP_INTERVAL_SEC", "0.2")), gt=0.01, le=5.0
    )
    state_shape: tuple[int, int, int] = (224, 224, 3)
    action_size: int = 3


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    ensure_repo_root_on_path()
    return Settings()
