"""AI integration service connecting the existing CNN perception model and DQN agent."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.core.config import Settings, ensure_repo_root_on_path
from backend.app.services.simulation_adapter import utc_now_iso

logger = logging.getLogger(__name__)

ACTION_LABELS: Dict[int, str] = {
    0: "steer_left",
    1: "keep_straight",
    2: "steer_right",
}


@dataclass
class AIDecisionResult:
    """Result returned by AIService.predict_action()."""

    inference_available: bool
    inference_source: str
    weights_loaded: bool
    model_trained: bool
    model_architecture: str
    action_labels: Dict[int, str]
    selected_action: Optional[int]
    selected_action_label: Optional[str]
    q_values: Optional[List[float]]
    epsilon: Optional[float]
    evaluated_at: Optional[str]
    note: str
    error: Optional[str] = None


class AIService:
    """Connects existing models/cnn_model.py, agent/dqn_agent.py, and utils/preprocess.py."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._agent: Any = None
        self._preprocess_fn: Any = None
        self._initialized = False
        self._initializing = False
        self._init_lock = threading.Lock()
        self._init_error: Optional[str] = None
        self._weights_loaded = False
        self._last_decision: Optional[AIDecisionResult] = None

    def start_async_init(self) -> None:
        """Start AI module import/initialization in a background thread so /api/health never stalls."""
        if self._initialized or self._init_error is not None or self._initializing:
            return
        self._initializing = True
        worker = threading.Thread(target=self.initialize, name="ai-init-worker", daemon=True)
        worker.start()

    def initialize(self) -> None:
        """Import existing ML/RL modules and initialize DQNAgent without retraining."""
        with self._init_lock:
            if self._initialized or self._init_error is not None:
                self._initializing = False
                return

            self._initializing = True
            ensure_repo_root_on_path()
            try:
                from agent.dqn_agent import DQNAgent
                from utils.preprocess import preprocess

                self._preprocess_fn = preprocess
                self._agent = DQNAgent(
                    state_shape=self.settings.state_shape,
                    action_size=self.settings.action_size,
                )

                # Check whether real pretrained weights exist and load them only if explicitly present.
                weights_path = self.settings.model_weights_path
                if weights_path and Path(weights_path).is_file():
                    self._agent.model.load_weights(weights_path)
                    self._weights_loaded = True
                    logger.info("Loaded model weights from %s", weights_path)
                else:
                    self._weights_loaded = False
                    logger.warning(
                        "Initialized existing DQNAgent/CNN without trained weights "
                        "(no pretrained weights file available)."
                    )

                self._initialized = True
            except Exception as exc:
                self._init_error = f"{type(exc).__name__}: {exc}"
                self._initialized = False
                logger.error("Failed to initialize existing AI modules: %s", self._init_error)
            finally:
                self._initializing = False

    @property
    def is_available(self) -> bool:
        if not self._initialized and self._init_error is None:
            self.start_async_init()
            return False
        return self._initialized and self._agent is not None

    @property
    def weights_loaded(self) -> bool:
        return self._weights_loaded

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    def _prepare_observation(self, frame: np.ndarray) -> np.ndarray:
        """Prepare observation using utils/preprocess.py while avoiding double 1/255 scaling."""
        arr = np.asarray(frame)
        # utils/preprocess.py divides by 255.0 unconditionally; if an upstream stub
        # (such as CarEnv) already emits floats in [0, 1], scale to [0, 255] first
        # so utils.preprocess.preprocess produces valid [0, 1] float inputs.
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
            arr = (arr * 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)

        processed = self._preprocess_fn(arr)
        processed = np.asarray(processed, dtype=np.float32)
        return np.reshape(processed, (1, *self.settings.state_shape))

    def predict_action(self, observation: np.ndarray) -> AIDecisionResult:
        """Run actual CNN+DQN forward pass on an observation; never fabricates Q-values."""
        if not self.is_available:
            initializing = self._initializing or (not self._initialized and self._init_error is None)
            result = AIDecisionResult(
                inference_available=False,
                inference_source="initializing" if initializing else "unavailable",
                weights_loaded=False,
                model_trained=False,
                model_architecture="models.cnn_model.build_model + agent.dqn_agent.DQNAgent",
                action_labels=ACTION_LABELS,
                selected_action=None,
                selected_action_label=None,
                q_values=None,
                epsilon=None,
                evaluated_at=utc_now_iso(),
                note=(
                    "CNN/DQN modules are initializing in background."
                    if initializing
                    else "Existing CNN/DQN inference is unavailable in this environment."
                ),
                error=(
                    "Initializing TensorFlow/CNN/DQN modules in background..."
                    if initializing
                    else self._init_error
                ),
            )
            self._last_decision = result
            return result

        try:
            state_batch = self._prepare_observation(observation)
            q_tensor = self._agent.model.predict(state_batch, verbose=0)
            q_values = [round(float(v), 6) for v in q_tensor[0]]
            selected_action = int(np.argmax(q_tensor[0]))
            note = (
                "Predicted using loaded model weights."
                if self._weights_loaded
                else "Actual forward pass from existing CNN/DQN with UNTRAINED (randomly initialized) weights; no pretrained checkpoint is loaded."
            )
            result = AIDecisionResult(
                inference_available=True,
                inference_source="existing_dqn_cnn",
                weights_loaded=self._weights_loaded,
                model_trained=self._weights_loaded,
                model_architecture="models.cnn_model.build_model + agent.dqn_agent.DQNAgent",
                action_labels=ACTION_LABELS,
                selected_action=selected_action,
                selected_action_label=ACTION_LABELS.get(selected_action, "unknown"),
                q_values=q_values,
                epsilon=float(self._agent.epsilon),
                evaluated_at=utc_now_iso(),
                note=note,
                error=None,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.exception("CNN/DQN inference failed")
            result = AIDecisionResult(
                inference_available=False,
                inference_source="error",
                weights_loaded=self._weights_loaded,
                model_trained=self._weights_loaded,
                model_architecture="models.cnn_model.build_model + agent.dqn_agent.DQNAgent",
                action_labels=ACTION_LABELS,
                selected_action=None,
                selected_action_label=None,
                q_values=None,
                epsilon=float(self._agent.epsilon) if self._agent is not None else None,
                evaluated_at=utc_now_iso(),
                note="CNN/DQN inference failed during forward pass.",
                error=err,
            )

        self._last_decision = result
        return result

    def get_latest_decision(self) -> AIDecisionResult:
        """Return the latest real AI decision, or current readiness status if not yet evaluated."""
        if self._last_decision is not None and not (self._last_decision.inference_source == "initializing" and (self._initialized or self._init_error is not None)):
            return self._last_decision

        if not self.is_available:
            initializing = self._initializing or (not self._initialized and self._init_error is None)
            return AIDecisionResult(
                inference_available=False,
                inference_source="initializing" if initializing else "unavailable",
                weights_loaded=False,
                model_trained=False,
                model_architecture="models.cnn_model.build_model + agent.dqn_agent.DQNAgent",
                action_labels=ACTION_LABELS,
                selected_action=None,
                selected_action_label=None,
                q_values=None,
                epsilon=None,
                evaluated_at=None,
                note=(
                    "CNN/DQN modules are initializing in background."
                    if initializing
                    else "Existing CNN/DQN modules could not be initialized."
                ),
                error=(
                    "Initializing TensorFlow/CNN/DQN modules in background..."
                    if initializing
                    else self._init_error
                ),
            )

        return AIDecisionResult(
            inference_available=True,
            inference_source="existing_dqn_cnn_idle",
            weights_loaded=self._weights_loaded,
            model_trained=self._weights_loaded,
            model_architecture="models.cnn_model.build_model + agent.dqn_agent.DQNAgent",
            action_labels=ACTION_LABELS,
            selected_action=None,
            selected_action_label=None,
            q_values=None,
            epsilon=float(self._agent.epsilon),
            evaluated_at=None,
            note=(
                "AI model is initialized (untrained weights) and awaiting simulation observation. "
                "Start the simulation to run inference."
                if not self._weights_loaded
                else "AI model is initialized with loaded weights and awaiting observation."
            ),
            error=None,
        )

    def get_health_summary(self) -> Dict[str, Any]:
        """Return non-blocking health metadata for GET /api/health."""
        if not self._initialized and self._init_error is None:
            self.start_async_init()
            return {
                "available": False,
                "inference_source": "initializing",
                "weights_loaded": False,
                "model_trained": False,
                "error": "Initializing TensorFlow/CNN/DQN modules in background...",
            }
        return {
            "available": self._initialized and self._agent is not None,
            "inference_source": "existing_dqn_cnn" if self._initialized else "unavailable",
            "weights_loaded": self._weights_loaded,
            "model_trained": self._weights_loaded,
            "error": self._init_error,
        }
