"""DQN autonomous decision-making, training, and checkpoint service."""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.core.config import Settings, ensure_repo_root_on_path
from backend.app.services.simulation_adapter import utc_now_iso
from backend.app.services.training_history_store import TrainingHistoryStore
from backend.app.simulation.entities import ControlAction

logger = logging.getLogger(__name__)

DQN_ACTION_TO_CONTROL: Dict[int, ControlAction] = {
    0: ControlAction.TURN_LEFT,
    1: ControlAction.MAINTAIN_LANE,
    2: ControlAction.TURN_RIGHT,
}


@dataclass
class DQNStatusInfo:
    """Readiness and configuration state of the existing DQNAgent."""

    agent_loaded: bool
    weights_loaded: bool
    model_trained: bool
    training_status: str  # "untrained" | "trained" | "training" | "unavailable"
    training_active: bool
    autonomous_active: bool
    control_mode: str  # "idle" | "manual" | "autonomous_dqn" | "fallback_rule"
    framework: str
    architecture: str
    state_shape: List[int]
    action_size: int
    action_mapping: Dict[int, str]
    epsilon: Optional[float] = None
    gamma: Optional[float] = None
    memory_size: int = 0
    target_network_synced: bool = False
    checkpoint_path: Optional[str] = None
    episode: int = 0
    step: int = 0
    current_reward: Optional[float] = None
    error: Optional[str] = None


@dataclass
class DQNActionDecision:
    """Single action decision produced by the DQN agent (never fabricated)."""

    available: bool
    inference_source: str
    weights_loaded: bool
    model_trained: bool
    selected_action: Optional[int] = None
    mapped_control_action: Optional[str] = None
    q_values: Optional[List[float]] = None
    epsilon: Optional[float] = None
    selection_mode: Optional[str] = None
    episode: int = 0
    step: int = 0
    reward: Optional[float] = None
    inference_time_ms: Optional[float] = None
    evaluated_at: Optional[str] = None
    note: str = ""
    error: Optional[str] = None


class DQNAutonomousService:
    """Wraps existing agent/dqn_agent.py and models/cnn_model.py for autonomous driving & RL."""

    def __init__(
        self,
        settings: Settings,
        history_store: Optional[TrainingHistoryStore] = None,
    ) -> None:
        self.settings = settings
        self.history_store = history_store
        self._lock = threading.RLock()
        self._agent: Any = None
        self._target_model: Any = None
        self._preprocess_fn: Any = None
        self._initializing: bool = False
        self._agent_loaded: bool = False
        self._weights_loaded: bool = False
        self._target_synced: bool = False
        self._checkpoint_path: Optional[str] = None
        self._load_error: Optional[str] = None
        self._training_active: bool = False
        self._active_session_id: Optional[str] = None
        self._current_training_episode: Optional[int] = None
        self._training_stop_event = threading.Event()
        self._training_thread: Optional[threading.Thread] = None
        self._training_episodes: List[Dict[str, Any]] = []
        self._last_decision: Optional[DQNActionDecision] = None
        self._target_update_steps: int = 50
        self._train_steps_counter: int = 0

    def _discover_checkpoint_path(self) -> Optional[Path]:
        if self.settings.model_weights_path:
            configured = Path(self.settings.model_weights_path)
            if configured.is_file():
                return configured
        if self.settings.checkpoints_dir.exists():
            for pattern in ("dqn_best.weights.h5", "dqn_latest.weights.h5", "*.weights.h5", "*.h5", "*.keras"):
                matches = sorted(self.settings.checkpoints_dir.glob(pattern))
                if matches:
                    return matches[0]
        for pattern in ("*.weights.h5", "*.h5", "*.keras"):
            matches = sorted(self.settings.repo_root.glob(pattern))
            if matches:
                return matches[0]
        return None

    def start_async_init(self) -> None:
        """Load DQNAgent in a background thread so API startup remains non-blocking."""
        if self._agent_loaded or self._load_error is not None or self._initializing:
            return
        self._initializing = True
        threading.Thread(
            target=self.load_agent, name="dqn-agent-loader", daemon=True
        ).start()

    def load_agent(self) -> None:
        """Instantiate existing DQNAgent + target network once and load checkpoints if present."""
        with self._lock:
            if self._agent_loaded or self._load_error is not None:
                self._initializing = False
                return

            self._initializing = True
            ensure_repo_root_on_path()
            try:
                from agent.dqn_agent import DQNAgent
                from models.cnn_model import build_model
                from utils.preprocess import preprocess

                agent = DQNAgent(
                    state_shape=self.settings.state_shape,
                    action_size=self.settings.action_size,
                )
                target_model = build_model(
                    self.settings.state_shape,
                    self.settings.action_size,
                )
                target_model.set_weights(agent.model.get_weights())

                self._agent = agent
                self._target_model = target_model
                self._preprocess_fn = preprocess
                self._agent_loaded = True
                self._target_synced = True

                ckpt = self._discover_checkpoint_path()
                if ckpt is not None:
                    self.load_checkpoint(ckpt)
                else:
                    self._weights_loaded = False
                    self._checkpoint_path = None
                    logger.warning(
                        "DQNAgent initialized without trained checkpoint (status=untrained)."
                    )
            except Exception as exc:
                self._agent = None
                self._target_model = None
                self._agent_loaded = False
                self._weights_loaded = False
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.error("DQN agent unavailable: %s", self._load_error)
            finally:
                self._initializing = False

    @property
    def is_available(self) -> bool:
        if not self._agent_loaded and self._load_error is None:
            self.start_async_init()
            return False
        return self._agent_loaded and self._agent is not None

    @property
    def weights_loaded(self) -> bool:
        return self._weights_loaded

    @property
    def checkpoint_path(self) -> Optional[str]:
        return self._checkpoint_path

    @property
    def active_session_id(self) -> Optional[str]:
        return self._active_session_id

    @property
    def current_training_episode(self) -> Optional[int]:
        return self._current_training_episode

    @property
    def init_error(self) -> Optional[str]:
        if self._initializing and self._load_error is None:
            return "Initializing TensorFlow DQN agent in background..."
        return self._load_error

    def prepare_state(self, observation: np.ndarray) -> np.ndarray:
        """Validate & preprocess simulation camera observation via utils/preprocess.py."""
        if observation is None:
            raise ValueError("Invalid sensor input: camera observation is None.")
        arr = np.asarray(observation)
        if arr.size == 0 or arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"Invalid sensor input: expected (H, W, 3) RGB observation, got shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Invalid sensor input: observation contains NaN or Inf values.")

        ensure_repo_root_on_path()
        if self._preprocess_fn is None:
            from utils.preprocess import preprocess

            self._preprocess_fn = preprocess

        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        processed = np.asarray(self._preprocess_fn(arr), dtype=np.float32)
        return np.reshape(processed, (1, *self.settings.state_shape))

    def select_action(
        self,
        observation: np.ndarray,
        episode: int = 0,
        step: int = 0,
        explore: bool = False,
    ) -> DQNActionDecision:
        """Select a discrete driving action from actual DQNAgent Q-values."""
        with self._lock:
            if not self.is_available:
                decision = DQNActionDecision(
                    available=False,
                    inference_source="unavailable",
                    weights_loaded=False,
                    model_trained=False,
                    episode=episode,
                    step=step,
                    evaluated_at=utc_now_iso(),
                    note="DQN agent is unavailable; cannot compute Q-values.",
                    error=self.init_error,
                )
                self._last_decision = decision
                return decision

            try:
                state_batch = self.prepare_state(observation)
                t0 = time.perf_counter()
                q_tensor = self._agent.model.predict(state_batch, verbose=0)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                q_values = [round(float(v), 6) for v in q_tensor[0]]

                if explore and float(np.random.rand()) <= float(self._agent.epsilon):
                    selected = int(np.random.randint(self.settings.action_size))
                    selection_mode = "epsilon_greedy_explore"
                else:
                    selected = int(np.argmax(q_tensor[0]))
                    selection_mode = "dqn_q_policy"

                mapped_control = DQN_ACTION_TO_CONTROL.get(
                    selected, ControlAction.MAINTAIN_LANE
                )
                decision = DQNActionDecision(
                    available=True,
                    inference_source=(
                        "existing_dqn_trained"
                        if self._weights_loaded
                        else "existing_dqn_untrained"
                    ),
                    weights_loaded=self._weights_loaded,
                    model_trained=self._weights_loaded,
                    selected_action=selected,
                    mapped_control_action=mapped_control.value,
                    q_values=q_values,
                    epsilon=round(float(self._agent.epsilon), 6),
                    selection_mode=selection_mode,
                    episode=episode,
                    step=step,
                    inference_time_ms=round(elapsed_ms, 3),
                    evaluated_at=utc_now_iso(),
                    note=(
                        "Action selected from trained DQN checkpoint."
                        if self._weights_loaded
                        else "Action selected by UNTRAINED DQN weights (no checkpoint loaded)."
                    ),
                    error=None,
                )
                self._last_decision = decision
                return decision
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                logger.exception("DQN action selection failed")
                decision = DQNActionDecision(
                    available=False,
                    inference_source="error",
                    weights_loaded=self._weights_loaded,
                    model_trained=self._weights_loaded,
                    episode=episode,
                    step=step,
                    evaluated_at=utc_now_iso(),
                    note="DQN action selection raised an exception.",
                    error=err,
                )
                self._last_decision = decision
                return decision

    def update_last_reward(self, reward: float, episode: int, step: int) -> None:
        with self._lock:
            if self._last_decision is not None:
                self._last_decision.reward = round(float(reward), 4)
                self._last_decision.episode = episode
                self._last_decision.step = step

    def train_step(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        batch_size: int = 16,
    ) -> Optional[float]:
        """Record transition in DQNAgent replay buffer and run vectorized Bellman update with target net."""
        with self._lock:
            if not self.is_available:
                return None

            s_batch = self.prepare_state(state)
            ns_batch = self.prepare_state(next_state)
            # Store single-sample tensors in existing DQNAgent.memory
            self._agent.remember(s_batch[0], int(action), float(reward), ns_batch[0], bool(done))

            if len(self._agent.memory) < batch_size:
                return None

            indices = np.random.choice(len(self._agent.memory), size=batch_size, replace=False)
            minibatch = [self._agent.memory[idx] for idx in indices]

            states = np.stack([item[0] for item in minibatch], axis=0)
            actions = np.array([item[1] for item in minibatch], dtype=np.int32)
            rewards = np.array([item[2] for item in minibatch], dtype=np.float32)
            next_states = np.stack([item[3] for item in minibatch], axis=0)
            dones = np.array([item[4] for item in minibatch], dtype=bool)

            target_q = self._agent.model.predict(states, verbose=0)
            next_q = self._target_model.predict(next_states, verbose=0)
            max_next_q = np.max(next_q, axis=1)

            for i in range(batch_size):
                target_q[i, actions[i]] = (
                    rewards[i]
                    if dones[i]
                    else rewards[i] + float(self._agent.gamma) * float(max_next_q[i])
                )

            history = self._agent.model.fit(states, target_q, epochs=1, verbose=0)
            loss_val = None
            if history and hasattr(history, "history") and "loss" in history.history:
                loss_val = float(history.history["loss"][0])

            self._train_steps_counter += 1
            if self._train_steps_counter % self._target_update_steps == 0:
                self._target_model.set_weights(self._agent.model.get_weights())
                self._target_synced = True

            return loss_val

    def decay_epsilon(self) -> float:
        with self._lock:
            if self._agent is None:
                return 1.0
            if self._agent.epsilon > self._agent.epsilon_min:
                self._agent.epsilon = max(
                    float(self._agent.epsilon_min),
                    float(self._agent.epsilon) * float(self._agent.epsilon_decay),
                )
            return float(self._agent.epsilon)

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        """Persist current DQN weights to checkpoints/."""
        with self._lock:
            if not self._agent_loaded or self._agent is None:
                raise RuntimeError("Cannot save checkpoint: DQN agent is not loaded.")
            self.settings.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            target_path = path or (self.settings.checkpoints_dir / "dqn_latest.weights.h5")
            self._agent.model.save_weights(str(target_path))
            self._checkpoint_path = str(target_path)
            self._weights_loaded = True
            logger.info("Saved DQN checkpoint to %s", target_path)
            return target_path

    def load_checkpoint(self, path: Path) -> None:
        """Load saved weights into both online Q-network and target network."""
        with self._lock:
            if not self._agent_loaded or self._agent is None:
                raise RuntimeError("Cannot load checkpoint: DQN agent is not loaded.")
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {path}")
            self._agent.model.load_weights(str(path))
            if self._target_model is not None:
                self._target_model.set_weights(self._agent.model.get_weights())
                self._target_synced = True
            self._checkpoint_path = str(path)
            self._weights_loaded = True
            logger.info("Loaded DQN checkpoint from %s", path)

    def _backup_best_checkpoint(self, best_path: Path) -> Optional[str]:
        """Back up an existing best checkpoint before replacing it with a strictly higher-reward model."""
        if not best_path.is_file():
            return None
        backup_dir = self.settings.checkpoints_dir / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now_iso().replace(":", "").replace("-", "").replace(".", "_")
        backup_path = backup_dir / f"dqn_best_backup_{stamp}.weights.h5"
        shutil.copy2(best_path, backup_path)
        return str(backup_path)

    def _persist_training_metrics(self) -> None:
        self.settings.logs_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.settings.logs_dir / "training_metrics.json"
        episodes_data = (
            self.history_store.list_episodes()
            if self.history_store is not None
            else self._training_episodes
        )
        out_path.write_text(
            json.dumps({"episodes": episodes_data}, indent=2),
            encoding="utf-8",
        )

    def train_on_local_env(
        self,
        episodes: int = 3,
        max_steps: int = 40,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Run synchronous DQN RL episodes against the local Phase 2 simulation engine."""
        with self._lock:
            if not self.is_available:
                raise RuntimeError(self.init_error or "DQN agent unavailable.")
            if self._training_active:
                return list(self._training_episodes)
            self._training_active = True
            self._training_stop_event.clear()

        from backend.app.services.local_fallback_adapter import (
            LocalFallbackSimulationAdapter,
        )

        adapter = LocalFallbackSimulationAdapter(
            image_size=(self.settings.state_shape[0], self.settings.state_shape[1])
        )
        adapter.connect()

        session_id = (
            self.history_store.create_session(
                source="dqn_training",
                mode="local_fallback",
                target_episodes=episodes,
            )
            if self.history_store is not None
            else None
        )
        self._active_session_id = session_id

        historical_best = (
            self.history_store.get_best_recorded_reward("dqn_training")
            if self.history_store is not None
            else None
        )
        best_reward = historical_best if historical_best is not None else float("-inf")
        session_status = "completed"

        try:
            for ep_idx in range(1, episodes + 1):
                if self._training_stop_event.is_set():
                    session_status = "stopped"
                    break

                global_ep_num = (
                    self.history_store.next_episode_number()
                    if self.history_store is not None
                    else len(self._training_episodes) + 1
                )
                self._current_training_episode = global_ep_num

                ep_started_iso = utc_now_iso()
                ep_started_perf = time.perf_counter()
                step_res = adapter.reset()
                state = step_res.observation
                ep_reward = 0.0
                losses: List[float] = []
                inf_times: List[float] = []
                speed_mps_samples: List[float] = []
                collisions = 0
                steps_run = 0
                ep_train_time_sec = 0.0
                outcome = "timeout"
                distance_travelled_m = 0.0

                for step_num in range(1, max_steps + 1):
                    if self._training_stop_event.is_set():
                        outcome = "stopped"
                        session_status = "stopped"
                        break
                    decision = self.select_action(
                        state, episode=global_ep_num, step=step_num, explore=True
                    )
                    if decision.inference_time_ms is not None:
                        inf_times.append(float(decision.inference_time_ms))
                    action = (
                        decision.selected_action
                        if decision.selected_action is not None
                        else 1
                    )
                    next_res = adapter.step(action, control_source="dqn_training")
                    ep_reward += float(next_res.reward)
                    steps_run = step_num

                    tel = next_res.telemetry or {}
                    if tel.get("speed_mps") is not None:
                        speed_mps_samples.append(float(tel["speed_mps"]))
                    if tel.get("distance_travelled_m") is not None:
                        distance_travelled_m = float(tel["distance_travelled_m"])
                    if tel.get("collision"):
                        collisions += 1

                    train_t0 = time.perf_counter()
                    loss = self.train_step(
                        state,
                        action,
                        next_res.reward,
                        next_res.observation,
                        next_res.done,
                        batch_size=batch_size,
                    )
                    ep_train_time_sec += time.perf_counter() - train_t0
                    if loss is not None:
                        losses.append(loss)

                    state = next_res.observation
                    if next_res.done:
                        if tel.get("collision"):
                            outcome = "collision"
                        elif tel.get("destination_reached"):
                            outcome = "success"
                        else:
                            outcome = "timeout"
                        break

                ep_duration_sec = time.perf_counter() - ep_started_perf
                ep_completed_iso = utc_now_iso()
                eps = self.decay_epsilon()
                avg_loss = round(sum(losses) / len(losses), 6) if losses else None
                avg_inf = round(sum(inf_times) / len(inf_times), 4) if inf_times else None
                avg_speed_mps = (
                    round(sum(speed_mps_samples) / len(speed_mps_samples), 4)
                    if speed_mps_samples
                    else None
                )
                avg_speed_kmh = (
                    round(avg_speed_mps * 3.6, 4) if avg_speed_mps is not None else None
                )

                with self._lock:
                    latest_ckpt_path = self.save_checkpoint(
                        self.settings.checkpoints_dir / "dqn_latest.weights.h5"
                    )
                    ckpt_name = latest_ckpt_path.name
                    is_new_best = ep_reward > best_reward
                    backed_up_from: Optional[str] = None
                    best_ckpt_path: Optional[Path] = None
                    if is_new_best:
                        best_reward = ep_reward
                        best_target = self.settings.checkpoints_dir / "dqn_best.weights.h5"
                        backed_up_from = self._backup_best_checkpoint(best_target)
                        best_ckpt_path = self.save_checkpoint(best_target)
                        ckpt_name = best_ckpt_path.name

                    if self.history_store is not None and session_id is not None:
                        recorded = self.history_store.record_episode(
                            session_id=session_id,
                            session_episode_index=ep_idx,
                            episode=global_ep_num,
                            source="dqn_training",
                            total_reward=ep_reward,
                            duration_sec=ep_duration_sec,
                            steps=steps_run,
                            collisions=collisions,
                            outcome=outcome,
                            average_speed_mps=avg_speed_mps,
                            average_speed_kmh=avg_speed_kmh,
                            distance_travelled_m=distance_travelled_m,
                            loss=avg_loss,
                            epsilon=eps,
                            training_time_sec=ep_train_time_sec if losses else None,
                            inference_time_ms=avg_inf,
                            checkpoint_name=ckpt_name,
                            started_at=ep_started_iso,
                            completed_at=ep_completed_iso,
                        )
                        recorded_ep_id = recorded["episode_id"]
                        self.history_store.record_checkpoint(
                            checkpoint_name=latest_ckpt_path.name,
                            file_path=str(latest_ckpt_path),
                            checkpoint_role="latest",
                            session_id=session_id,
                            episode_id=recorded_ep_id,
                            episode=global_ep_num,
                            episode_reward=ep_reward,
                            is_best=False,
                            saved_at=ep_completed_iso,
                        )
                        if best_ckpt_path is not None:
                            self.history_store.record_checkpoint(
                                checkpoint_name=best_ckpt_path.name,
                                file_path=str(best_ckpt_path),
                                checkpoint_role="best",
                                session_id=session_id,
                                episode_id=recorded_ep_id,
                                episode=global_ep_num,
                                episode_reward=ep_reward,
                                is_best=True,
                                backed_up_from=backed_up_from,
                                saved_at=ep_completed_iso,
                            )
                        self._training_episodes.append(recorded)
                    else:
                        entry = {
                            "episode": global_ep_num,
                            "reward": round(ep_reward, 4),
                            "total_reward": round(ep_reward, 4),
                            "average_reward": round(ep_reward / max(1, steps_run), 6),
                            "duration_sec": round(ep_duration_sec, 4),
                            "steps": steps_run,
                            "collisions": collisions,
                            "outcome": outcome,
                            "average_speed_mps": avg_speed_mps,
                            "average_speed_kmh": avg_speed_kmh,
                            "distance_travelled_m": round(distance_travelled_m, 4),
                            "epsilon": round(eps, 6),
                            "loss": avg_loss,
                            "training_time_sec": round(ep_train_time_sec, 4) if losses else None,
                            "inference_time_ms": avg_inf,
                            "checkpoint_name": ckpt_name,
                            "started_at": ep_started_iso,
                            "completed_at": ep_completed_iso,
                        }
                        self._training_episodes.append(entry)

                    self._persist_training_metrics()
        except Exception:
            session_status = "failed"
            raise
        finally:
            adapter.disconnect()
            if self.history_store is not None and session_id is not None:
                self.history_store.finish_session(session_id, status=session_status)
            with self._lock:
                self._training_active = False
                self._active_session_id = None
                self._current_training_episode = None

        return list(self._training_episodes)

    def stop_training(self) -> None:
        self._training_stop_event.set()

    def get_status(
        self,
        autonomous_active: bool,
        control_mode: str,
        episode: int,
        step: int,
        current_reward: Optional[float],
    ) -> DQNStatusInfo:
        with self._lock:
            if not self._agent_loaded and self._load_error is None:
                self.start_async_init()
                training_status = "initializing"
            elif not self._agent_loaded:
                training_status = "unavailable"
            elif self._training_active:
                training_status = "training"
            elif self._weights_loaded:
                training_status = "trained"
            else:
                training_status = "untrained"

            return DQNStatusInfo(
                agent_loaded=self._agent_loaded,
                weights_loaded=self._weights_loaded,
                model_trained=self._weights_loaded,
                training_status=training_status,
                training_active=self._training_active,
                autonomous_active=autonomous_active,
                control_mode=control_mode,
                framework="tensorflow.keras",
                architecture="agent.dqn_agent.DQNAgent + models.cnn_model.build_model",
                state_shape=list(self.settings.state_shape),
                action_size=self.settings.action_size,
                action_mapping={k: v.value for k, v in DQN_ACTION_TO_CONTROL.items()},
                epsilon=round(float(self._agent.epsilon), 6) if self._agent is not None else None,
                gamma=float(self._agent.gamma) if self._agent is not None else None,
                memory_size=len(self._agent.memory) if self._agent is not None else 0,
                target_network_synced=self._target_synced,
                checkpoint_path=self._checkpoint_path,
                episode=episode,
                step=step,
                current_reward=current_reward,
                error=self.init_error if not self._agent_loaded else None,
            )

    def get_latest_action(self) -> DQNActionDecision:
        with self._lock:
            if self._last_decision is not None and not (
                self._last_decision.inference_source == "initializing"
                and (self._agent_loaded or self._load_error is not None)
            ):
                return self._last_decision

            if not self.is_available:
                initializing = self._initializing or (
                    not self._agent_loaded and self._load_error is None
                )
                return DQNActionDecision(
                    available=False,
                    inference_source="initializing" if initializing else "unavailable",
                    weights_loaded=False,
                    model_trained=False,
                    evaluated_at=None,
                    note=(
                        "DQN agent is initializing in background."
                        if initializing
                        else "DQN agent is unavailable in this environment."
                    ),
                    error=self.init_error,
                )

            return DQNActionDecision(
                available=True,
                inference_source="existing_dqn_idle",
                weights_loaded=self._weights_loaded,
                model_trained=self._weights_loaded,
                epsilon=round(float(self._agent.epsilon), 6),
                evaluated_at=None,
                note=(
                    "DQN agent initialized with trained checkpoint; awaiting autonomous start."
                    if self._weights_loaded
                    else "DQN agent initialized without trained weights (untrained)."
                ),
                error=None,
            )

    def get_metrics(self, persisted_episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            episodes = (
                list(self._training_episodes)
                if self._training_episodes
                else list(persisted_episodes)
            )
            return {
                "metrics_available": len(episodes) > 0,
                "weights_loaded": self._weights_loaded,
                "model_trained": self._weights_loaded,
                "training_active": self._training_active,
                "epsilon": round(float(self._agent.epsilon), 6) if self._agent is not None else None,
                "memory_size": len(self._agent.memory) if self._agent is not None else 0,
                "checkpoint_path": self._checkpoint_path,
                "total_episodes": len(episodes),
                "episodes": episodes,
                "message": (
                    f"Recorded {len(episodes)} DQN training episode(s)."
                    if episodes
                    else "No DQN training metrics recorded yet; no fake metrics generated."
                ),
            }
