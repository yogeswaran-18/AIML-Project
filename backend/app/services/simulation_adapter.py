"""Simulation adapter interface and shared telemetry structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SimulationStepResult:
    """Standardized output produced by any simulation adapter on reset/step."""

    observation: np.ndarray
    reward: float
    done: bool
    telemetry: Dict[str, Any] = field(default_factory=dict)


class BaseSimulationAdapter(ABC):
    """Abstract interface decoupling simulation backends from the API and AI layers."""

    mode: str = "base"
    mode_description: str = "Abstract simulation adapter"

    @abstractmethod
    def connect(self) -> None:
        """Initialize resources or connect to the simulator."""

    @abstractmethod
    def disconnect(self) -> None:
        """Release simulator resources cleanly."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the simulation backend is connected and ready."""

    @abstractmethod
    def reset(self) -> SimulationStepResult:
        """Reset simulation episode and return initial observation and telemetry."""

    @abstractmethod
    def step(
        self, action: int | str, control_source: str = "none"
    ) -> SimulationStepResult:
        """Advance simulation by one discrete or named action and return updated state."""

    @abstractmethod
    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        """Return the most recent telemetry snapshot, if available."""

    def get_environment_snapshot(self) -> Dict[str, Any]:
        """Return world road layout, obstacles, and collision metadata."""
        return {
            "detection_source": "unavailable",
            "road": None,
            "ego_vehicle": None,
            "static_obstacles": [],
            "traffic_vehicles": [],
            "detected_obstacles": [],
            "nearest_obstacle_distance_m": None,
            "obstacles_in_front_count": 0,
            "collision": False,
            "collision_type": "none",
            "collided_obstacle_id": None,
            "lane_invasion": False,
            "road_boundary_violation": False,
            "destination_reached": False,
        }
