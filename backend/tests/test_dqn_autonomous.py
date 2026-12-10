"""Unit and integration tests for Phase 5 DQNAutonomousService and SimulationManager."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.app.core.config import get_settings
from backend.app.core.exceptions import (
    AIModelUnavailableError,
    SimulationConflictError,
    SimulationStateError,
)
from backend.app.services.ai_service import AIService
from backend.app.services.dqn_service import DQNAutonomousService
from backend.app.services.simulation_manager import SimulationManager


class _FakeHistory:
    def __init__(self, loss_val: float) -> None:
        self.history = {"loss": [loss_val]}


class _FakeQNetwork:
    """Keras-compatible fake Q-network for unit-testing RL updates/checkpoints without TF DLLs."""

    def __init__(self, fixed_q: list[float], fail_on_predict: bool = False) -> None:
        self.fixed_q = np.array(fixed_q, dtype=np.float32)
        self.fail_on_predict = fail_on_predict
        self._weights = [self.fixed_q.copy()]
        self.fit_calls = 0

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        if self.fail_on_predict:
            raise RuntimeError("Simulated DQN predict error")
        return np.tile(self._weights[0], (batch.shape[0], 1))

    def fit(self, states: np.ndarray, targets: np.ndarray, epochs: int = 1, verbose: int = 0):
        self.fit_calls += 1
        loss = float(np.mean((targets - self.predict(states)) ** 2))
        return _FakeHistory(loss)

    def get_weights(self):
        return [w.copy() for w in self._weights]

    def set_weights(self, weights) -> None:
        self._weights = [np.array(w, dtype=np.float32).copy() for w in weights]

    def save_weights(self, path: str) -> None:
        Path(path).write_text(json.dumps(self._weights[0].tolist()), encoding="utf-8")

    def load_weights(self, path: str) -> None:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        self._weights = [np.array(loaded, dtype=np.float32)]


class _FakeDQNAgent:
    def __init__(self, fixed_q: list[float]) -> None:
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.model = _FakeQNetwork(fixed_q)

    def remember(self, state, action, reward, next_state, done) -> None:
        self.memory.append((state, action, reward, next_state, done))


def _wire_fake_dqn(
    service: DQNAutonomousService,
    fixed_q: list[float],
    weights_loaded: bool = True,
) -> None:
    fake_agent = _FakeDQNAgent(fixed_q)
    fake_target = _FakeQNetwork(fixed_q)
    service._agent = fake_agent
    service._target_model = fake_target
    service._agent_loaded = True
    service._weights_loaded = weights_loaded
    service._target_synced = True
    service._target_update_steps = 2


class TestDQNAutonomousService(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = get_settings()
        self.dqn = DQNAutonomousService(self.settings)

    def test_real_load_reports_honest_status(self) -> None:
        self.dqn.load_agent()
        status = self.dqn.get_status(False, "idle", 0, 0, None)
        self.assertFalse(status.weights_loaded)
        self.assertIn(status.training_status, ("unavailable", "untrained"))

    def test_state_preparation_and_action_mapping(self) -> None:
        _wire_fake_dqn(self.dqn, [0.1, 2.5, 0.3], weights_loaded=True)
        obs = np.full((224, 224, 3), 128, dtype=np.uint8)
        state = self.dqn.prepare_state(obs)
        self.assertEqual(state.shape, (1, 224, 224, 3))
        self.assertEqual(state.dtype, np.float32)

        decision = self.dqn.select_action(obs, episode=1, step=1, explore=False)
        self.assertTrue(decision.available)
        self.assertEqual(decision.selected_action, 1)
        self.assertEqual(decision.mapped_control_action, "maintain_lane")
        self.assertEqual(len(decision.q_values), 3)

        # Verify left & right steering mappings
        self.dqn._agent.model.set_weights([[4.0, 0.2, 0.1]])
        self.assertEqual(
            self.dqn.select_action(obs).mapped_control_action, "turn_left"
        )
        self.dqn._agent.model.set_weights([[0.1, 0.2, 4.0]])
        self.assertEqual(
            self.dqn.select_action(obs).mapped_control_action, "turn_right"
        )

    def test_training_updates_target_sync_and_checkpoints(self) -> None:
        _wire_fake_dqn(self.dqn, [0.2, 1.0, 0.4], weights_loaded=False)
        s0 = np.zeros((224, 224, 3), dtype=np.uint8)
        s1 = np.ones((224, 224, 3), dtype=np.uint8) * 50

        for step_idx in range(6):
            loss = self.dqn.train_step(s0, 1, 0.8, s1, step_idx == 5, batch_size=4)
            if step_idx >= 3:
                self.assertIsNotNone(loss)

        self.assertEqual(self.dqn._agent.model.fit_calls, 3)
        old_eps = self.dqn._agent.epsilon
        new_eps = self.dqn.decay_epsilon()
        self.assertLess(new_eps, old_eps)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_dqn.weights.h5"
            self.dqn._agent.model.set_weights([[9.0, 8.0, 7.0]])
            saved = self.dqn.save_checkpoint(ckpt_path)
            self.assertTrue(saved.is_file())

            self.dqn._agent.model.set_weights([[0.0, 0.0, 0.0]])
            self.dqn.load_checkpoint(ckpt_path)
            self.assertEqual(
                self.dqn._agent.model.get_weights()[0].tolist(), [9.0, 8.0, 7.0]
            )
            self.assertEqual(
                self.dqn._target_model.get_weights()[0].tolist(), [9.0, 8.0, 7.0]
            )


class TestAutonomousSimulationIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = get_settings()
        self.ai_service = AIService(self.settings)
        self.dqn_service = DQNAutonomousService(self.settings)
        self.manager = SimulationManager(
            self.settings, self.ai_service, dqn_service=self.dqn_service
        )

    def tearDown(self) -> None:
        self.manager.stop()

    def test_unavailable_and_missing_checkpoint_guards(self) -> None:
        self.dqn_service._load_error = "TensorFlow blocked"
        with self.assertRaises(AIModelUnavailableError):
            self.manager.start_autonomous(mode="local_fallback")

        _wire_fake_dqn(self.dqn_service, [0.1, 1.5, 0.2], weights_loaded=False)
        with self.assertRaises(SimulationStateError):
            self.manager.start_autonomous(mode="local_fallback", allow_untrained=False)

    def test_autonomous_driving_conflict_prevention_and_safety_stop(self) -> None:
        _wire_fake_dqn(self.dqn_service, [0.1, 2.0, 0.3], weights_loaded=True)
        status = self.manager.start_autonomous(mode="local_fallback")
        self.assertTrue(status.autonomous_active)
        self.assertEqual(status.control_mode, "autonomous_dqn")

        # Manual control must be rejected while autonomous mode is active
        with self.assertRaises(SimulationConflictError):
            self.manager.apply_vehicle_control("accelerate", steps=1)

        # Allow autonomous loop to execute several DQN steps
        time.sleep(0.75)
        tel = self.manager.get_telemetry()
        self.assertGreater(tel.step, 0)
        self.assertGreater(tel.distance_travelled_m, 0.0)
        self.assertGreater(tel.speed_kmh, 0.0)
        self.assertIsNotNone(tel.reward)

        # Safety stop halts vehicle and switches back to manual control
        stopped_status = self.manager.stop_autonomous()
        self.assertFalse(stopped_status.autonomous_active)
        self.assertEqual(stopped_status.control_mode, "manual")
        self.assertEqual(stopped_status.active_control_source, "autonomous_safety_stop")

        # Manual control now works cleanly
        tel_after = self.manager.apply_vehicle_control("accelerate", steps=3)
        self.assertGreater(tel_after.speed_kmh, 0.0)

    def test_safe_stop_on_dqn_inference_error(self) -> None:
        _wire_fake_dqn(self.dqn_service, [0.1, 2.0, 0.3], weights_loaded=True)
        self.manager.start_autonomous(mode="local_fallback")
        time.sleep(0.25)

        # Inject runtime failure inside DQN predict
        self.dqn_service._agent.model.fail_on_predict = True
        time.sleep(0.45)

        st = self.manager.get_status()
        self.assertFalse(st.autonomous_active)
        self.assertFalse(st.running)
        self.assertEqual(st.control_mode, "error_safe_stop")
        self.assertIsNotNone(st.last_error)


if __name__ == "__main__":
    unittest.main()
