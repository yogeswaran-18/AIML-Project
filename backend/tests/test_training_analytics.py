"""Unit and integration tests for Phase 6 training metrics collection, persistence, checkpoints, and APIs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
from starlette.requests import Request

from backend.app.api.routes import (
    get_training_episode_detail,
    get_training_history,
    get_training_metrics,
    get_training_status,
)
from backend.app.core.config import Settings
from backend.app.services.ai_service import AIService
from backend.app.services.dqn_service import DQNAutonomousService
from backend.app.services.metrics_service import MetricsService
from backend.app.services.simulation_manager import SimulationManager
from backend.app.services.training_history_store import TrainingHistoryStore

try:
    from backend.tests.test_dqn_autonomous import _wire_fake_dqn
except ImportError:
    from test_dqn_autonomous import _wire_fake_dqn


def _build_temp_settings(tmpdir: str) -> Settings:
    root = Path(tmpdir)
    return Settings(
        logs_dir=root / "logs",
        training_db_path=root / "logs" / "training_history.db",
        checkpoints_dir=root / "checkpoints",
        model_weights_path=None,
    )


def _mock_request(
    settings: Settings,
    metrics_service: MetricsService,
    dqn_service: DQNAutonomousService,
    simulation_manager: SimulationManager,
) -> Request:
    app_obj = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics_service=metrics_service,
            dqn_service=dqn_service,
            simulation_manager=simulation_manager,
        )
    )
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/training/metrics",
        "headers": [],
        "app": app_obj,
    }
    return Request(scope)


class TestTrainingHistoryStoreAndMetrics(unittest.TestCase):
    def test_empty_state_returns_no_fake_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = _build_temp_settings(tmpdir)
            store = TrainingHistoryStore(settings.training_db_path)
            metrics_svc = MetricsService(settings, history_store=store)

            metrics = metrics_svc.get_training_metrics()
            self.assertFalse(metrics.metrics_available)
            self.assertEqual(metrics.total_episodes, 0)
            self.assertEqual(metrics.episodes, [])
            self.assertIsNone(metrics.average_reward)
            self.assertIsNone(metrics.best_reward)
            self.assertEqual(metrics.checkpoints, [])

            history = metrics_svc.get_training_history()
            self.assertFalse(history.history_available)
            self.assertEqual(history.total_sessions, 0)
            self.assertEqual(history.episodes, [])

    def test_no_duplicates_and_persistence_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = _build_temp_settings(tmpdir)
            store1 = TrainingHistoryStore(settings.training_db_path)
            s1 = store1.create_session(source="dqn_training", target_episodes=2)

            rec1 = store1.record_episode(
                session_id=s1,
                session_episode_index=1,
                source="dqn_training",
                total_reward=12.5,
                steps=25,
                collisions=0,
                outcome="success",
                duration_sec=1.5,
                average_speed_mps=8.0,
                average_speed_kmh=28.8,
                distance_travelled_m=60.0,
                loss=0.125,
                epsilon=0.95,
                training_time_sec=0.4,
                inference_time_ms=2.1,
                checkpoint_name="dqn_best.weights.h5",
            )
            # Re-recording exact same (session_id, session_episode_index) must NOT duplicate
            rec1_dup = store1.record_episode(
                session_id=s1,
                session_episode_index=1,
                source="dqn_training",
                total_reward=999.0,
                steps=1,
                collisions=1,
                outcome="collision",
            )
            self.assertEqual(rec1["episode_id"], rec1_dup["episode_id"])
            self.assertEqual(len(store1.list_episodes()), 1)

            # Record a second episode with missing optional metrics (stays None, not invented)
            store1.record_episode(
                session_id=s1,
                session_episode_index=2,
                source="simulation_local_fallback",
                total_reward=-10.0,
                steps=12,
                collisions=1,
                outcome="collision",
                duration_sec=0.8,
                average_speed_mps=5.0,
                average_speed_kmh=18.0,
                distance_travelled_m=22.0,
                loss=None,
                epsilon=None,
                training_time_sec=None,
                inference_time_ms=None,
            )
            store1.finish_session(s1, "completed")

            # Simulate process restart with new store + metrics service on same SQLite file
            store_restarted = TrainingHistoryStore(settings.training_db_path)
            metrics_restarted = MetricsService(settings, history_store=store_restarted)
            loaded = metrics_restarted.get_training_metrics()

            self.assertTrue(loaded.metrics_available)
            self.assertEqual(loaded.total_episodes, 2)
            self.assertEqual(loaded.successful_episodes, 1)
            self.assertEqual(loaded.failed_episodes, 1)
            self.assertEqual(loaded.total_collisions, 1)
            self.assertAlmostEqual(loaded.average_reward, 1.25, places=4)
            self.assertIsNone(loaded.episodes[1].loss)
            self.assertIsNone(loaded.episodes[1].training_time_sec)
            self.assertEqual(loaded.episodes[0].running_average_reward, 12.5)
            self.assertEqual(loaded.episodes[1].running_average_reward, 1.25)

    def test_dqn_training_sessions_append_history_and_backup_best_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = _build_temp_settings(tmpdir)
            store = TrainingHistoryStore(settings.training_db_path)
            dqn = DQNAutonomousService(settings, history_store=store)
            _wire_fake_dqn(dqn, [0.1, 2.0, 0.3], weights_loaded=False)

            # Session 1: 2 episodes -> saves latest & best
            eps_s1 = dqn.train_on_local_env(episodes=2, max_steps=10, batch_size=4)
            self.assertEqual(len(eps_s1), 2)
            self.assertTrue((settings.checkpoints_dir / "dqn_latest.weights.h5").is_file())
            self.assertTrue((settings.checkpoints_dir / "dqn_best.weights.h5").is_file())

            # Session 2: appends 2 more episodes -> total 4 episodes (never overwrites session 1)
            dqn.train_on_local_env(episodes=2, max_steps=12, batch_size=4)
            all_episodes = store.list_episodes()
            self.assertEqual(len(all_episodes), 4)
            self.assertEqual([e["episode"] for e in all_episodes], [1, 2, 3, 4])

            # Checkpoints recorded with timestamps and episode attribution; if best was replaced, backup exists
            ckpts = store.list_checkpoints()
            best_ckpts = [c for c in ckpts if c["is_best"]]
            self.assertGreaterEqual(len(best_ckpts), 1)
            if len(best_ckpts) > 1:
                latest_best = best_ckpts[0]
                self.assertIsNotNone(latest_best["backed_up_from"])
                self.assertTrue(Path(latest_best["backed_up_from"]).is_file())

    def test_simulation_manager_records_completed_episode_and_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = _build_temp_settings(tmpdir)
            store = TrainingHistoryStore(settings.training_db_path)
            ai_service = AIService(settings)
            dqn = DQNAutonomousService(settings, history_store=store)
            metrics_svc = MetricsService(settings, history_store=store)
            manager = SimulationManager(
                settings, ai_service, dqn_service=dqn, history_store=store
            )

            try:
                # Drive until collision or completion to produce real simulation episode metrics
                manager.start(mode="local_fallback", use_ai_control=False, manual_mode=True)
                # Steer right repeatedly from lane center to collide with road boundary / obstacle or accelerate straight into obs_barrier_1
                for _ in range(40):
                    tel = manager.apply_vehicle_control("accelerate", steps=2)
                    if tel.done:
                        break
                manager.stop()

                req = _mock_request(settings, metrics_svc, dqn, manager)
                tr_status = get_training_status(req)
                tr_metrics = get_training_metrics(req)
                tr_history = get_training_history(req, session_id=None, limit=None)

                self.assertGreaterEqual(tr_status.total_episodes, 1)
                self.assertTrue(tr_metrics.metrics_available)
                self.assertGreaterEqual(tr_history.total_sessions, 1)
                ep0 = tr_history.episodes[0]
                self.assertIsNotNone(ep0.episode_id)
                self.assertIsNotNone(ep0.completed_at)
                # Simulation without DQN training has no DQN loss -> stays None
                self.assertIsNone(ep0.loss)

                detail = get_training_episode_detail(req, ep0.episode_id)
                self.assertEqual(detail.episode.episode_id, ep0.episode_id)

                with self.assertRaises(HTTPException) as ctx:
                    get_training_episode_detail(req, 999999)
                self.assertEqual(ctx.exception.status_code, 404)
            finally:
                manager.stop()


if __name__ == "__main__":
    unittest.main()
