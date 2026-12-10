"""Local simulation adapter powered by the Phase 2 AutonomousSimulationEngine."""

from __future__ import annotations

import base64
import logging
import struct
import zlib
from typing import Any, Dict, Optional

import numpy as np

from backend.app.services.simulation_adapter import (
    BaseSimulationAdapter,
    SimulationStepResult,
    utc_now_iso,
)
from backend.app.simulation.config import SimulationConfig
from backend.app.simulation.engine import AutonomousSimulationEngine
from backend.app.simulation.entities import ControlAction, normalize_action

logger = logging.getLogger(__name__)


def _encode_rgb_png_data_url(rgb_uint8: np.ndarray) -> str:
    """Encode an RGB uint8 numpy image to a base64 PNG data URL without extra deps."""
    height, width, _ = rgb_uint8.shape
    raw_rows = b"".join(b"\x00" + rgb_uint8[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows, level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


class LocalFallbackSimulationAdapter(BaseSimulationAdapter):
    """Local 2D multi-lane simulation engine adapter used when CARLA is unavailable."""

    mode = "local_fallback"
    mode_description = (
        "Local 2D multi-lane autonomous driving simulation engine "
        "(explicitly separated from live CARLA)"
    )

    def __init__(
        self,
        image_size: tuple[int, int] = (224, 224),
        config: Optional[SimulationConfig] = None,
    ) -> None:
        self.height, self.width = image_size
        self.engine = AutonomousSimulationEngine(config=config)
        self._connected = False
        self._latest_telemetry: Optional[Dict[str, Any]] = None

    def connect(self) -> None:
        self.engine.initialize_simulation()
        self.engine.start_simulation()
        self._connected = True
        logger.info("Initialized LocalFallbackSimulationAdapter with Phase 2 SimulationEngine")

    def disconnect(self) -> None:
        self.engine.stop_simulation()
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def suggest_fallback_action(self) -> ControlAction:
        """Geometric lane & obstacle-avoidance rule controller (NOT CNN perception)."""
        return self.engine.suggest_fallback_action()

    def _build_telemetry_payload(
        self, control_source: str, note: str
    ) -> Dict[str, Any]:
        base = self.engine.get_telemetry_dict()
        preview = _encode_rgb_png_data_url(
            self.engine.render_front_frame((112, 112))
        )
        base.update(
            {
                "mode": self.mode,
                "timestamp": utc_now_iso(),
                "control_source": control_source,
                "frame_preview_data_url": preview,
                "note": note,
            }
        )
        return base

    def reset(self) -> SimulationStepResult:
        if not self._connected:
            self.connect()
        self.engine.reset_simulation()
        obs = self.engine.render_front_frame((self.height, self.width))
        telemetry = self._build_telemetry_payload(
            control_source="reset",
            note="Local Phase 2 simulation engine reset to starting position.",
        )
        self._latest_telemetry = telemetry
        return SimulationStepResult(
            observation=obs, reward=0.0, done=False, telemetry=telemetry
        )

    def step(
        self, action: int | str, control_source: str = "none"
    ) -> SimulationStepResult:
        if not self._connected:
            self.connect()

        normalized = normalize_action(action)
        self.engine.execute_vehicle_action(normalized)
        state_telemetry = self.engine.update_vehicle_state()

        obs = self.engine.render_front_frame((self.height, self.width))
        telemetry = self._build_telemetry_payload(
            control_source=control_source,
            note="Local Phase 2 simulation step (multi-lane physics + geometric obstacle detection; not CARLA).",
        )
        self._latest_telemetry = telemetry
        return SimulationStepResult(
            observation=obs,
            reward=float(state_telemetry["reward"]),
            done=bool(state_telemetry["done"]),
            telemetry=telemetry,
        )

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        return self._latest_telemetry

    def get_environment_snapshot(self) -> Dict[str, Any]:
        return self.engine.get_environment_snapshot()
