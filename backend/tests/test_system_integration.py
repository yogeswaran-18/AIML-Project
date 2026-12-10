"""End-to-end full system integration and reliability tests for Phase 8."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.services.ai_service import AIService
from backend.app.services.dqn_service import DQNAutonomousService
from backend.app.services.metrics_service import MetricsService
from backend.app.services.perception_service import CNNPerceptionService
from backend.app.services.simulation_manager import SimulationManager
from backend.app.services.training_history_store import TrainingHistoryStore

try:
    from backend.tests.test_cnn_perception import _DummyKerasModel
    from backend.tests.test_dqn_autonomous import _wire_fake_dqn
except ImportError:
    from test_cnn_perception import _DummyKerasModel
    from test_dqn_autonomous import _wire_fake_dqn


class TestPhase8FullSystemIntegration(unittest.TestCase):
    def test_end_to_end_camera_cnn_dqn_sim_reward_analytics_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            settings = Settings(
                logs_dir=root / "logs",
                training_db_path=root / "logs" / "training_history.db",
                checkpoints_dir=root / "checkpoints",
            )
            store = TrainingHistoryStore(settings.training_db_path)
            ai_service = AIService(settings)
            perception = CNNPerceptionService(settings)
            perception._model = _DummyKerasModel()
            perception._model_loaded = True
            perception._weights_loaded = True

            dqn = DQNAutonomousService(settings, history_store=store)
            _wire_fake_dqn(dqn, [0.1, 2.0, 0.3], weights_loaded=True)
            metrics = MetricsService(settings, history_store=store)
            manager = SimulationManager(
                settings,
                ai_service,
                dqn_service=dqn,
                history_store=store,
                perception_service=perception,
            )

            try:
                # 1. Start autonomous DQN in local_fallback
                st = manager.start_autonomous(mode="local_fallback")
                self.assertTrue(st.autonomous_active)
                time.sleep(0.75)

                # 2. Verify CNN perception processed actual simulation camera frame
                latest_cnn = perception.get_latest()
                self.assertTrue(latest_cnn.inference_successful)
                self.assertEqual(latest_cnn.frame_source, "local_fallback_camera")
                self.assertEqual(latest_cnn.image_shape, [224, 224, 3])
                self.assertIsNotNone(latest_cnn.inference_time_ms)

                # 3. Verify DQN produced real Q-values & vehicle moved
                latest_act = dqn.get_latest_action()
                self.assertTrue(latest_act.available)
                self.assertEqual(latest_act.mapped_control_action, "maintain_lane")
                self.assertIsNotNone(latest_act.q_values)

                tel = manager.get_telemetry()
                self.assertGreater(tel.step, 0)
                self.assertGreater(tel.distance_travelled_m, 0.0)
                self.assertIsNotNone(tel.reward)

                # 4. Run training episodes -> persist into SQLite -> read via MetricsService
                dqn.stop_training()
                manager.stop_autonomous()
                manager.stop()

                episodes = dqn.train_on_local_env(episodes=1, max_steps=12, batch_size=4)
                self.assertGreaterEqual(len(episodes), 1)
                summary = metrics.get_training_metrics(loaded_checkpoint_path=dqn.checkpoint_path)
                self.assertTrue(summary.metrics_available)
                self.assertGreaterEqual(summary.total_episodes, 1)
            finally:
                manager.stop()

    def test_invalid_sensor_input_rejected_and_triggers_safe_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            settings = Settings(
                logs_dir=root / "logs",
                training_db_path=root / "logs" / "training_history.db",
                checkpoints_dir=root / "checkpoints",
            )
            dqn = DQNAutonomousService(settings)
            _wire_fake_dqn(dqn, [0.1, 2.0, 0.3], weights_loaded=True)

            # NaN & bad shape rejected in prepare_state
            bad_nan = np.full((224, 224, 3), np.nan, dtype=np.float32)
            with self.assertRaises(ValueError):
                dqn.prepare_state(bad_nan)
            with self.assertRaises(ValueError):
                dqn.prepare_state(np.zeros((10, 10), dtype=np.uint8))

            ai_service = AIService(settings)
            manager = SimulationManager(settings, ai_service, dqn_service=dqn)
            try:
                manager.start_autonomous(mode="local_fallback")
                # Inject corrupt NaN camera observation
                with manager._lock:
                    manager._last_observation = bad_nan
                time.sleep(0.45)
                st = manager.get_status()
                self.assertFalse(st.autonomous_active)
                self.assertFalse(st.running)
                self.assertEqual(st.control_mode, "error_safe_stop")
            finally:
                manager.stop()

    def test_configuration_validation_bounds(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(port=70000)
        with self.assertRaises(ValidationError):
            Settings(carla_timeout_sec=0.0)
        with self.assertRaises(ValidationError):
            Settings(sim_step_interval_sec=-1.0)


if __name__ == "__main__":
    unittest.main()
