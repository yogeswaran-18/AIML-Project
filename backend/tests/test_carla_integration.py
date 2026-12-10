"""Verification tests for Phase 7 CARLA adapter honest unavailability, error handling, and action mapping."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from backend.app.core.config import get_settings
from backend.app.core.exceptions import SimulationConnectionError, SimulationStateError
from backend.app.services.ai_service import AIService
from backend.app.services.carla_adapter import (
    CarlaSimulationAdapter,
    control_action_to_carla_params,
    is_carla_sdk_installed,
)
from backend.app.services.simulation_manager import SimulationManager


class TestCarlaHonestUnavailabilityAndContracts(unittest.TestCase):
    def test_real_carla_absent_reports_honest_disconnected_state(self) -> None:
        settings = get_settings()
        ai_service = AIService(settings)
        manager = SimulationManager(settings, ai_service)

        status = manager.get_carla_status()
        self.assertEqual(status["carla_sdk_installed"], is_carla_sdk_installed())
        self.assertFalse(status["connected"])
        self.assertEqual(status["active_simulation_mode"], "local_fallback")
        self.assertFalse(status["sensors"]["rgb_camera"])
        self.assertFalse(status["sensors"]["collision_sensor"])
        self.assertFalse(status["sensors"]["lane_invasion_sensor"])

        # CARLA telemetry must never fall back to local simulation telemetry
        tel = manager.get_carla_telemetry()
        self.assertFalse(tel.available)
        self.assertEqual(tel.mode, "carla")
        self.assertIsNone(tel.frame_preview_data_url)

        if not is_carla_sdk_installed():
            with self.assertRaises(SimulationConnectionError):
                manager.start(mode="carla")

        with self.assertRaises(SimulationConnectionError):
            manager.get_carla_vehicles()

        with self.assertRaises(SimulationConnectionError):
            manager.reset_carla()

    def test_action_mapping_and_invalid_map_validation_unit(self) -> None:
        left = control_action_to_carla_params(0)
        straight = control_action_to_carla_params(1)
        right = control_action_to_carla_params(2)
        stop = control_action_to_carla_params("stop_vehicle")

        self.assertEqual(left["action_name"], "turn_left")
        self.assertLess(left["steer"], 0.0)
        self.assertEqual(straight["action_name"], "maintain_lane")
        self.assertEqual(straight["steer"], 0.0)
        self.assertEqual(right["action_name"], "turn_right")
        self.assertGreater(right["steer"], 0.0)
        self.assertTrue(stop["hand_brake"])
        self.assertEqual(stop["brake"], 1.0)

        adapter = CarlaSimulationAdapter()
        resolved = adapter._resolve_target_map(
            ["/Game/Carla/Maps/Town01", "/Game/Carla/Maps/Town03"], "Town03"
        )
        self.assertEqual(resolved, "/Game/Carla/Maps/Town03")

        with self.assertRaises(SimulationStateError):
            adapter._resolve_target_map(["/Game/Carla/Maps/Town01"], "InvalidMap99")

    def test_sensor_callbacks_and_rgb_conversion_unit(self) -> None:
        adapter = CarlaSimulationAdapter(image_size=(4, 4))
        # Synthetic BGRA camera buffer -> converts to RGB cleanly
        bgra = np.zeros((4, 4, 4), dtype=np.uint8)
        bgra[:, :, 0] = 10  # B
        bgra[:, :, 1] = 20  # G
        bgra[:, :, 2] = 30  # R
        bgra[:, :, 3] = 255
        fake_image = SimpleNamespace(
            height=4, width=4, frame=42, raw_data=bgra.tobytes()
        )
        adapter._on_rgb_image(fake_image)
        frame = adapter._read_camera_frame(target_frame=42)
        self.assertEqual(frame.shape, (4, 4, 3))
        self.assertEqual(tuple(frame[0, 0].tolist()), (30, 20, 10))

        # Collision & lane invasion callbacks record structured events
        adapter._on_collision(
            SimpleNamespace(
                frame=43,
                other_actor=SimpleNamespace(type_id="static.wall"),
                normal_impulse=SimpleNamespace(x=3.0, y=4.0, z=0.0),
            )
        )
        self.assertTrue(adapter._collision_detected)
        self.assertEqual(adapter._collision_events[-1]["other_actor"], "static.wall")
        self.assertAlmostEqual(adapter._collision_events[-1]["impulse_magnitude"], 5.0)

        adapter._on_lane_invasion(
            SimpleNamespace(
                frame=44,
                crossed_lane_markings=[SimpleNamespace(type="Solid")],
            )
        )
        self.assertTrue(adapter._lane_invasion_detected)
        self.assertEqual(adapter._lane_invasion_events[-1]["crossed_markings"], ["Solid"])

    def test_local_simulation_remains_operational(self) -> None:
        settings = get_settings()
        ai_service = AIService(settings)
        manager = SimulationManager(settings, ai_service)
        try:
            st = manager.start(mode="local_fallback", use_ai_control=False, manual_mode=True)
            self.assertTrue(st.running)
            self.assertEqual(st.mode, "local_fallback")
            tel = manager.apply_vehicle_control("accelerate", steps=3)
            self.assertGreater(tel.speed_kmh, 0.0)
        finally:
            manager.stop()


if __name__ == "__main__":
    unittest.main()
