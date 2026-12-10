"""Unit tests for the Phase 2 Autonomous Driving Simulation Engine and adapters."""

from __future__ import annotations

import unittest

from backend.app.core.config import get_settings
from backend.app.core.exceptions import SimulationConnectionError
from backend.app.services.ai_service import AIService
from backend.app.services.local_fallback_adapter import LocalFallbackSimulationAdapter
from backend.app.services.simulation_manager import SimulationManager
from backend.app.simulation.config import SimulationConfig
from backend.app.simulation.engine import AutonomousSimulationEngine
from backend.app.simulation.entities import ControlAction


class TestAutonomousSimulationEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = AutonomousSimulationEngine(SimulationConfig())
        self.engine.initialize_simulation()

    def test_start_stop_and_reset(self) -> None:
        self.engine.start_simulation()
        self.assertTrue(self.engine._running)
        for _ in range(5):
            self.engine.step(ControlAction.ACCELERATE)
        self.assertGreater(self.engine.ego.x, self.engine.config.start_x_m)
        self.assertGreater(self.engine.ego.distance_travelled_m, 0.0)

        self.engine.stop_simulation()
        self.assertFalse(self.engine._running)

        self.engine.reset_simulation()
        self.assertAlmostEqual(self.engine.ego.x, self.engine.config.start_x_m)
        self.assertAlmostEqual(self.engine.ego.y, self.engine.config.start_y_m)
        self.assertEqual(self.engine.ego.speed_mps, 0.0)
        self.assertEqual(self.engine.ego.distance_travelled_m, 0.0)

    def test_acceleration_braking_and_stop_vehicle(self) -> None:
        for _ in range(10):
            self.engine.step(ControlAction.ACCELERATE)
        accelerated_speed = self.engine.ego.speed_mps
        self.assertGreater(accelerated_speed, 2.0)
        self.assertGreater(self.engine.ego.acceleration_mps2, 0.0)

        for _ in range(5):
            self.engine.step(ControlAction.BRAKE)
        self.assertLess(self.engine.ego.speed_mps, accelerated_speed)
        self.assertLess(self.engine.ego.acceleration_mps2, 0.0)

        for _ in range(25):
            self.engine.step(ControlAction.STOP_VEHICLE)
        self.assertEqual(self.engine.ego.speed_mps, 0.0)

    def test_left_and_right_steering(self) -> None:
        for _ in range(8):
            self.engine.step(ControlAction.ACCELERATE)

        for _ in range(6):
            self.engine.step(ControlAction.TURN_LEFT)
        self.assertLess(self.engine.ego.steering_angle_deg, 0.0)
        self.assertLess(self.engine.ego.heading_deg, 0.0)
        self.assertLess(self.engine.ego.y, 0.0)

        self.engine.reset_simulation()
        for _ in range(8):
            self.engine.step(ControlAction.ACCELERATE)
        for _ in range(6):
            self.engine.step(ControlAction.TURN_RIGHT)
        self.assertGreater(self.engine.ego.steering_angle_deg, 0.0)
        self.assertGreater(self.engine.ego.heading_deg, 0.0)
        self.assertGreater(self.engine.ego.y, 0.0)

    def test_maintain_lane(self) -> None:
        self.engine.ego.y = 0.6
        self.engine.ego.heading_deg = 4.0
        self.engine.ego.speed_mps = 10.0
        for _ in range(15):
            self.engine.step(ControlAction.MAINTAIN_LANE)
        self.assertLess(abs(self.engine.ego.y), 0.6)

    def test_obstacle_detection_and_collision(self) -> None:
        # Place ego 25m behind obs_barrier_1 (x=85.0, y=0.0)
        self.engine.ego.x = 60.0
        self.engine.ego.y = 0.0
        detected = self.engine.detect_obstacles()
        self.assertTrue(len(detected) > 0)
        self.assertEqual(detected[0].id, "obs_barrier_1")
        self.assertTrue(detected[0].in_ego_corridor)
        self.assertLess(detected[0].distance_m, 26.0)

        # Move ego into collision overlap with obs_barrier_1
        self.engine.ego.x = 84.5
        self.engine.ego.y = 0.0
        collided, collision_type, obstacle_id = self.engine.check_collision()
        self.assertTrue(collided)
        self.assertEqual(collision_type, "static_obstacle")
        self.assertEqual(obstacle_id, "obs_barrier_1")

    def test_road_boundary_violation(self) -> None:
        self.engine.ego.y = self.engine.road.right_boundary_y + 0.1
        self.engine.check_collision()
        self.assertTrue(self.engine._road_boundary_violation)


class TestAdaptersAndManager(unittest.TestCase):
    def test_local_adapter_and_manager_controls(self) -> None:
        settings = get_settings()
        ai_service = AIService(settings)
        manager = SimulationManager(settings, ai_service)

        with self.assertRaises(SimulationConnectionError):
            manager.start(mode="carla")

        tel1 = manager.apply_vehicle_control("accelerate", steps=5)
        self.assertTrue(tel1.available)
        self.assertGreater(tel1.speed_kmh, 0.0)
        self.assertGreater(tel1.distance_travelled_m, 0.0)

        obs = manager.get_obstacles()
        self.assertTrue(obs.available)
        self.assertEqual(obs.detection_source, "geometric_simulator_state")
        self.assertGreaterEqual(obs.obstacles_in_front_count, 1)

        reset_status = manager.reset()
        self.assertEqual(reset_status.step_count, 0)
        manager.stop()

        adapter = LocalFallbackSimulationAdapter()
        adapter.connect()
        res = adapter.reset()
        self.assertEqual(res.observation.shape, (224, 224, 3))
        adapter.disconnect()


if __name__ == "__main__":
    unittest.main()
