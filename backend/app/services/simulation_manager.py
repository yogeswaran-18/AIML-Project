"""Simulation lifecycle manager coordinating adapters, AI inference, manual control, and streaming."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AIModelUnavailableError,
    SimulationConflictError,
    SimulationConnectionError,
    SimulationStateError,
)
from backend.app.schemas.api import (
    EnvironmentObstaclesResponse,
    SimulationMode,
    SimulationStatusResponse,
    VehicleTelemetryResponse,
)
from backend.app.services.ai_service import AIService
from backend.app.services.carla_adapter import (
    CarlaSimulationAdapter,
    ExistingCarEnvAdapter,
    is_carla_sdk_installed,
)
from backend.app.services.dqn_service import DQNAutonomousService
from backend.app.services.local_fallback_adapter import LocalFallbackSimulationAdapter
from backend.app.services.simulation_adapter import (
    BaseSimulationAdapter,
    SimulationStepResult,
    utc_now_iso,
)
from backend.app.services.training_history_store import TrainingHistoryStore
from backend.app.simulation.entities import ControlAction, normalize_action

logger = logging.getLogger(__name__)

AVAILABLE_ACTIONS = [action.value for action in ControlAction]


class SimulationManager:
    """Thread-safe controller managing simulation execution, vehicle control, and telemetry."""

    def __init__(
        self,
        settings: Settings,
        ai_service: AIService,
        dqn_service: Optional[DQNAutonomousService] = None,
        history_store: Optional[TrainingHistoryStore] = None,
        perception_service: Any = None,
    ) -> None:
        self.settings = settings
        self.ai_service = ai_service
        self.dqn_service = dqn_service
        self.history_store = history_store
        self.perception_service = perception_service
        self._lock = threading.RLock()

        self._mode: SimulationMode = self._validate_mode(settings.default_sim_mode)
        self._use_ai_control: bool = True
        self._manual_mode: bool = False
        self._autonomous_active: bool = False
        self._control_mode: str = "idle"
        self._manual_action: ControlAction = ControlAction.MAINTAIN_LANE
        self._running: bool = False
        self._started_at: Optional[str] = None
        self._last_error: Optional[str] = None
        self._active_control_source: str = "idle"
        self._episode: int = 0
        self._step_count: int = 0
        self._last_observation: Optional[np.ndarray] = None
        self._last_telemetry: Optional[Dict[str, Any]] = None

        self._sim_session_id: Optional[str] = None
        self._sim_session_ep_idx: int = 0
        self._ep_started_iso: str = utc_now_iso()
        self._ep_started_perf: float = time.perf_counter()
        self._ep_speed_mps: List[float] = []
        self._ep_inference_ms: List[float] = []
        self._ep_collisions: int = 0
        self._ep_total_reward: float = 0.0
        self._ep_steps: int = 0

        self._adapter: BaseSimulationAdapter = self._build_adapter(self._mode)
        if isinstance(self._adapter, LocalFallbackSimulationAdapter):
            # Pre-initialize road layout & obstacles so GET /api/environment/obstacles works before start
            self._adapter.engine.initialize_simulation()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    @staticmethod
    def _validate_mode(mode: str) -> SimulationMode:
        if mode in ("local_fallback", "existing_car_env", "carla"):
            return mode  # type: ignore[return-value]
        return "local_fallback"

    def _build_adapter(
        self,
        mode: SimulationMode,
        carla_host: Optional[str] = None,
        carla_port: Optional[int] = None,
        carla_map: Optional[str] = None,
        carla_vehicle_filter: Optional[str] = None,
        carla_synchronous_mode: Optional[bool] = None,
    ) -> BaseSimulationAdapter:
        if mode == "carla":
            return CarlaSimulationAdapter(
                host=carla_host or self.settings.carla_host,
                port=carla_port or self.settings.carla_port,
                timeout_sec=self.settings.carla_timeout_sec,
                map_name=carla_map or self.settings.carla_map,
                vehicle_filter=carla_vehicle_filter or self.settings.carla_vehicle_filter,
                synchronous_mode=(
                    carla_synchronous_mode
                    if carla_synchronous_mode is not None
                    else self.settings.carla_synchronous_mode
                ),
                fixed_delta_seconds=self.settings.carla_fixed_delta_seconds,
                image_size=(self.settings.state_shape[0], self.settings.state_shape[1]),
            )
        if mode == "existing_car_env":
            return ExistingCarEnvAdapter()
        if mode == "local_fallback":
            return LocalFallbackSimulationAdapter(
                image_size=(self.settings.state_shape[0], self.settings.state_shape[1])
            )
        raise SimulationStateError(f"Unsupported simulation mode: {mode}")

    def start(
        self,
        mode: SimulationMode = "local_fallback",
        use_ai_control: bool = True,
        manual_mode: bool = False,
        carla_host: Optional[str] = None,
        carla_port: Optional[int] = None,
        carla_map: Optional[str] = None,
        carla_vehicle_filter: Optional[str] = None,
        carla_synchronous_mode: Optional[bool] = None,
    ) -> SimulationStatusResponse:
        """Connect adapter, reset initial state, and start background step loop."""
        with self._lock:
            if self._running:
                return self.get_status()

            previous_mode = self._mode
            previous_adapter = self._adapter
            previous_use_ai = self._use_ai_control
            previous_manual = self._manual_mode

            self._last_error = None
            new_adapter = self._build_adapter(
                mode=mode,
                carla_host=carla_host,
                carla_port=carla_port,
                carla_map=carla_map,
                carla_vehicle_filter=carla_vehicle_filter,
                carla_synchronous_mode=carla_synchronous_mode,
            )

            try:
                new_adapter.connect()
                step_result = new_adapter.reset()
            except (SimulationConnectionError, SimulationStateError) as exc:
                new_adapter.disconnect()
                self._mode = previous_mode
                self._adapter = previous_adapter
                self._use_ai_control = previous_use_ai
                self._manual_mode = previous_manual
                self._last_error = exc.message
                self._running = False
                raise
            except Exception as exc:
                new_adapter.disconnect()
                self._mode = previous_mode
                self._adapter = previous_adapter
                self._use_ai_control = previous_use_ai
                self._manual_mode = previous_manual
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._running = False
                raise SimulationStateError(
                    f"Failed to start simulation: {self._last_error}"
                ) from exc

            previous_adapter.disconnect()
            self._mode = mode
            self._use_ai_control = use_ai_control
            self._manual_mode = manual_mode
            self._autonomous_active = False
            self._control_mode = "manual" if manual_mode else "fallback_rule"
            self._manual_action = ControlAction.MAINTAIN_LANE
            self._adapter = new_adapter

            self._last_observation = step_result.observation
            self._last_telemetry = step_result.telemetry
            self._episode = int(step_result.telemetry.get("episode", 1))
            self._step_count = int(step_result.telemetry.get("step", 0))
            self._started_at = utc_now_iso()
            self._running = True
            self._reset_episode_tracker(new_session=True)

            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_loop, name="simulation-worker", daemon=True
            )
            self._worker_thread.start()
            logger.info(
                "Simulation started in mode=%s use_ai_control=%s manual_mode=%s",
                mode,
                use_ai_control,
                manual_mode,
            )
            return self.get_status()

    def _reset_episode_tracker(self, new_session: bool = False) -> None:
        if new_session or self._sim_session_id is None:
            if self.history_store is not None:
                source = "autonomous_dqn" if self._autonomous_active else "simulation_run"
                self._sim_session_id = self.history_store.create_session(
                    source=source,
                    mode=self._mode,
                )
            else:
                self._sim_session_id = None
            self._sim_session_ep_idx = 0

        self._ep_started_iso = utc_now_iso()
        self._ep_started_perf = time.perf_counter()
        self._ep_speed_mps = []
        self._ep_inference_ms = []
        self._ep_collisions = 0
        self._ep_total_reward = 0.0
        self._ep_steps = 0

    def _track_step_metrics(
        self,
        result: SimulationStepResult,
        inference_time_ms: Optional[float] = None,
    ) -> None:
        tel = result.telemetry or {}
        self._ep_steps += 1
        self._ep_total_reward += float(result.reward)
        if tel.get("speed_mps") is not None:
            self._ep_speed_mps.append(float(tel["speed_mps"]))
        if tel.get("collision"):
            self._ep_collisions += 1
        if inference_time_ms is not None:
            self._ep_inference_ms.append(float(inference_time_ms))

    def _finalize_episode_metrics(
        self,
        result: SimulationStepResult,
        control_source: str,
    ) -> None:
        if self.history_store is None or self._ep_steps <= 0:
            self._reset_episode_tracker(new_session=False)
            return

        if self._sim_session_id is None:
            self._sim_session_id = self.history_store.create_session(
                source="autonomous_dqn" if self._autonomous_active else "simulation_run",
                mode=self._mode,
            )

        self._sim_session_ep_idx += 1
        tel = result.telemetry or {}
        if tel.get("collision"):
            outcome = "collision"
        elif tel.get("destination_reached"):
            outcome = "success"
        elif result.done:
            outcome = "timeout"
        else:
            outcome = "stopped"

        avg_speed_mps = (
            round(sum(self._ep_speed_mps) / len(self._ep_speed_mps), 4)
            if self._ep_speed_mps
            else None
        )
        avg_speed_kmh = (
            round(avg_speed_mps * 3.6, 4) if avg_speed_mps is not None else None
        )
        avg_inf_ms = (
            round(sum(self._ep_inference_ms) / len(self._ep_inference_ms), 4)
            if self._ep_inference_ms
            else None
        )
        eps = None
        if self._autonomous_active and self.dqn_service is not None:
            dqn_st = self.dqn_service.get_status(
                True, self._control_mode, self._episode, self._step_count, result.reward
            )
            eps = dqn_st.epsilon

        self.history_store.record_episode(
            session_id=self._sim_session_id,
            session_episode_index=self._sim_session_ep_idx,
            source=(
                "autonomous_dqn"
                if self._autonomous_active or "dqn" in control_source
                else f"simulation_{self._mode}"
            ),
            total_reward=self._ep_total_reward,
            duration_sec=time.perf_counter() - self._ep_started_perf,
            steps=self._ep_steps,
            collisions=self._ep_collisions,
            outcome=outcome,
            average_speed_mps=avg_speed_mps,
            average_speed_kmh=avg_speed_kmh,
            distance_travelled_m=(
                float(tel["distance_travelled_m"])
                if tel.get("distance_travelled_m") is not None
                else None
            ),
            loss=None,
            epsilon=eps,
            training_time_sec=None,
            inference_time_ms=avg_inf_ms,
            checkpoint_name=None,
            started_at=self._ep_started_iso,
            completed_at=utc_now_iso(),
        )
        self._reset_episode_tracker(new_session=False)

    def stop(self) -> SimulationStatusResponse:
        """Stop the background simulation loop and disconnect the adapter."""
        thread_to_join: Optional[threading.Thread] = None
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread_to_join = self._worker_thread
            self._worker_thread = None

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=2.0)

        with self._lock:
            self._adapter.disconnect()
            if self.history_store is not None and self._sim_session_id is not None:
                self.history_store.finish_session(self._sim_session_id, status="stopped")
                self._sim_session_id = None
            self._autonomous_active = False
            self._control_mode = "idle"
            self._active_control_source = "stopped"
            logger.info("Simulation stopped")
            return self.get_status()

    def start_autonomous(
        self,
        mode: SimulationMode = "local_fallback",
        allow_untrained: bool = False,
        carla_host: Optional[str] = None,
        carla_port: Optional[int] = None,
        carla_map: Optional[str] = None,
        carla_vehicle_filter: Optional[str] = None,
    ) -> SimulationStatusResponse:
        """Start autonomous DQN driving mode with safety & checkpoint validation."""
        with self._lock:
            if self.dqn_service is None or not self.dqn_service.is_available:
                err = (
                    self.dqn_service.init_error
                    if self.dqn_service is not None
                    else "DQN service is not configured."
                )
                raise AIModelUnavailableError(
                    f"Cannot start autonomous DQN driving: DQN agent is unavailable ({err})."
                )

            if not self.dqn_service.weights_loaded and not allow_untrained:
                raise SimulationStateError(
                    "Cannot start autonomous DQN mode: no trained DQN checkpoint is loaded. "
                    "Train the agent or pass allow_untrained=True explicitly."
                )

            if not self._running or self._mode != mode:
                if self._running:
                    self.stop()
                self.start(
                    mode=mode,
                    use_ai_control=True,
                    manual_mode=False,
                    carla_host=carla_host,
                    carla_port=carla_port,
                    carla_map=carla_map,
                    carla_vehicle_filter=carla_vehicle_filter,
                )

            self._manual_mode = False
            self._use_ai_control = True
            self._autonomous_active = True
            self._control_mode = "autonomous_dqn"
            self._active_control_source = "autonomous_dqn_agent"
            self._last_error = None
            logger.info(
                "Autonomous DQN driving started (mode=%s, weights_loaded=%s)",
                self._mode,
                self.dqn_service.weights_loaded,
            )
            return self.get_status()

    def stop_autonomous(self) -> SimulationStatusResponse:
        """Immediately halt autonomous DQN control and apply STOP_VEHICLE safety action."""
        with self._lock:
            self._autonomous_active = False
            self._manual_mode = True
            self._manual_action = ControlAction.STOP_VEHICLE
            self._control_mode = "manual"
            if isinstance(self._adapter, CarlaSimulationAdapter):
                self._adapter.emergency_stop()
            if self._adapter.is_connected():
                step_result = self._adapter.step(
                    ControlAction.STOP_VEHICLE.value,
                    control_source="autonomous_safety_stop",
                )
                self._last_observation = step_result.observation
                self._last_telemetry = step_result.telemetry
                self._episode = int(step_result.telemetry.get("episode", self._episode))
                self._step_count = int(step_result.telemetry.get("step", self._step_count))
            self._active_control_source = "autonomous_safety_stop"
            logger.info("Autonomous DQN driving stopped safely (STOP_VEHICLE applied)")
            return self.get_status()

    def reset(self) -> SimulationStatusResponse:
        """Reset vehicle state and environment entities while preserving mode/connection."""
        with self._lock:
            if not self._adapter.is_connected():
                if self._mode == "carla":
                    raise SimulationConnectionError(
                        "Cannot reset CARLA simulation while disconnected."
                    )
                self._adapter.connect()

            step_result = self._adapter.reset()
            self._last_observation = step_result.observation
            self._last_telemetry = step_result.telemetry
            self._episode = int(step_result.telemetry.get("episode", self._episode + 1))
            self._step_count = int(step_result.telemetry.get("step", 0))
            self._manual_action = ControlAction.MAINTAIN_LANE
            self._active_control_source = "reset"
            self._last_error = None
            self._reset_episode_tracker(new_session=False)
            logger.info("Simulation reset (mode=%s, episode=%d)", self._mode, self._episode)
            return self.get_status()

    def apply_vehicle_control(
        self,
        action: str,
        steps: int = 1,
        hold_manual: bool = False,
    ) -> VehicleTelemetryResponse:
        """Execute a named vehicle control action directly on the active simulation adapter."""
        try:
            normalized = normalize_action(action)
        except ValueError as exc:
            raise SimulationStateError(str(exc)) from exc

        with self._lock:
            if self._autonomous_active:
                raise SimulationConflictError(
                    "Autonomous DQN driving is active. Stop autonomous driving before sending manual vehicle controls."
                )

            if not self._adapter.is_connected():
                if self._mode == "carla":
                    raise SimulationConnectionError(
                        "CARLA adapter is not connected; cannot execute vehicle control."
                    )
                self._adapter.connect()
                reset_res = self._adapter.reset()
                self._last_observation = reset_res.observation
                self._last_telemetry = reset_res.telemetry

            self._control_mode = "manual"
            if hold_manual:
                self._manual_mode = True
                self._manual_action = normalized

            step_result = None
            for _ in range(max(1, steps)):
                step_result = self._adapter.step(
                    normalized.value, control_source="manual_api_control"
                )
                self._last_observation = step_result.observation
                self._last_telemetry = step_result.telemetry
                self._episode = int(step_result.telemetry.get("episode", self._episode))
                self._step_count = int(step_result.telemetry.get("step", self._step_count))
                self._active_control_source = "manual_api_control"
                self._track_step_metrics(step_result)
                if step_result.done:
                    self._finalize_episode_metrics(step_result, "manual_api_control")
                    break

            return self.get_telemetry()

    def _select_action(self, obs: np.ndarray) -> tuple[int | str, str]:
        """Select an action via CNN->DQN pipeline, manual hold, AI fallback, or rule fallback."""
        if obs is None or not isinstance(obs, np.ndarray) or obs.size == 0 or not np.isfinite(obs).all():
            raise ValueError("Invalid camera sensor input received by simulation loop.")

        if self.perception_service is not None and (
            self._autonomous_active or self._mode == "carla"
        ):
            p_status = self.perception_service.get_status()
            if p_status.model_loaded and p_status.weights_loaded:
                frame_source = (
                    "carla_rgb_camera" if self._mode == "carla" else f"{self._mode}_camera"
                )
                try:
                    self.perception_service.run_inference(
                        frame=obs, frame_source=frame_source, allow_untrained=False
                    )
                except Exception as exc:
                    logger.warning("CNN perception pass failed (%s): %s", frame_source, exc)

        if self._autonomous_active:
            if self.dqn_service is None:
                raise RuntimeError("DQN service unavailable during autonomous driving.")
            decision = self.dqn_service.select_action(
                obs, episode=self._episode, step=self._step_count, explore=False
            )
            if not decision.available or decision.mapped_control_action is None:
                raise RuntimeError(
                    decision.error or "DQN agent failed to select an autonomous action."
                )
            return decision.mapped_control_action, decision.inference_source

        if self._manual_mode:
            return self._manual_action.value, "manual_api_control"

        if self._use_ai_control:
            decision = self.ai_service.predict_action(obs)
            if decision.inference_available and decision.selected_action is not None:
                return decision.selected_action, "existing_dqn_cnn"

        if isinstance(self._adapter, LocalFallbackSimulationAdapter):
            return self._adapter.suggest_fallback_action().value, "fallback_rule_controller"
        return 1, "fallback_constant_straight"

    def _run_loop(self) -> None:
        """Background worker stepping the active simulation adapter at a fixed interval."""
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    if not self._running or self._last_observation is None:
                        break
                    obs = self._last_observation
                    was_autonomous = self._autonomous_active
                    action, control_source = self._select_action(obs)
                    self._active_control_source = control_source
                    result = self._adapter.step(action, control_source=control_source)
                    self._last_observation = result.observation
                    self._last_telemetry = result.telemetry
                    self._episode = int(result.telemetry.get("episode", self._episode))
                    self._step_count = int(result.telemetry.get("step", self._step_count))

                    inf_ms = None
                    if was_autonomous and self.dqn_service is not None:
                        self.dqn_service.update_last_reward(
                            result.reward, self._episode, self._step_count
                        )
                        latest_act = self.dqn_service.get_latest_action()
                        inf_ms = latest_act.inference_time_ms

                    self._track_step_metrics(result, inference_time_ms=inf_ms)

                    if result.done:
                        self._finalize_episode_metrics(result, control_source)
                        reset_res = self._adapter.reset()
                        self._last_observation = reset_res.observation
                        self._last_telemetry = reset_res.telemetry
                        self._episode = int(reset_res.telemetry.get("episode", self._episode))
                        self._step_count = int(reset_res.telemetry.get("step", 0))
            except Exception as exc:
                logger.exception("Simulation step error")
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    if self._autonomous_active and self._adapter.is_connected():
                        try:
                            halt_res = self._adapter.step(
                                ControlAction.STOP_VEHICLE.value,
                                control_source="error_safe_stop",
                            )
                            self._last_observation = halt_res.observation
                            self._last_telemetry = halt_res.telemetry
                        except Exception:
                            pass
                    self._autonomous_active = False
                    self._control_mode = "error_safe_stop"
                    self._running = False
                    self._active_control_source = "error"
                break

            self._stop_event.wait(self.settings.sim_step_interval_sec)

    def get_status(self) -> SimulationStatusResponse:
        with self._lock:
            tel = self._last_telemetry or {}
            return SimulationStatusResponse(
                running=self._running,
                mode=self._mode,
                mode_description=self._adapter.mode_description,
                connected=self._adapter.is_connected(),
                carla_sdk_available=is_carla_sdk_installed(),
                step_count=self._step_count,
                episode=self._episode,
                use_ai_control=self._use_ai_control,
                manual_mode=self._manual_mode,
                autonomous_active=self._autonomous_active,
                control_mode=self._control_mode,
                active_control_source=self._active_control_source,
                collision=bool(tel.get("collision", False)),
                destination_reached=bool(tel.get("destination_reached", False)),
                available_actions=AVAILABLE_ACTIONS,
                last_error=self._last_error,
                started_at=self._started_at,
            )

    def get_telemetry(self) -> VehicleTelemetryResponse:
        with self._lock:
            if self._last_telemetry is None:
                return VehicleTelemetryResponse(
                    available=False,
                    mode=self._mode,
                    episode=self._episode,
                    step=self._step_count,
                    control_source=self._active_control_source,
                    note="Simulation has not been started yet; no telemetry available.",
                )
            return VehicleTelemetryResponse(
                available=True,
                **self._last_telemetry,
            )

    def get_obstacles(self) -> EnvironmentObstaclesResponse:
        with self._lock:
            snapshot = self._adapter.get_environment_snapshot()
            return EnvironmentObstaclesResponse(
                mode=self._mode,
                available=snapshot.get("road") is not None,
                **snapshot,
            )

    def get_realtime_packet(self) -> Dict[str, Any]:
        """Combined status, telemetry, and environment snapshot for streaming."""
        with self._lock:
            return {
                "status": self.get_status().model_dump(),
                "telemetry": self.get_telemetry().model_dump(),
                "environment": self.get_obstacles().model_dump(),
            }

    def get_latest_camera_frame(self) -> tuple[Optional[np.ndarray], str]:
        """Return a copy of the latest simulation camera observation and its mode source."""
        with self._lock:
            if self._last_observation is None:
                return None, f"{self._mode}_no_frame"
            if self._mode == "carla":
                return np.copy(self._last_observation), "carla_rgb_camera"
            return np.copy(self._last_observation), f"{self._mode}_camera"

    def get_carla_status(self) -> Dict[str, Any]:
        """Return explicit CARLA runtime status without ever substituting local simulation data."""
        with self._lock:
            if isinstance(self._adapter, CarlaSimulationAdapter):
                details = self._adapter.get_status_details()
            else:
                details = {
                    "carla_sdk_installed": is_carla_sdk_installed(),
                    "connected": False,
                    "host": self.settings.carla_host,
                    "port": self.settings.carla_port,
                    "server_version": None,
                    "map_name": None,
                    "requested_map": self.settings.carla_map,
                    "available_maps": [],
                    "synchronous_mode": self.settings.carla_synchronous_mode,
                    "fixed_delta_seconds": self.settings.carla_fixed_delta_seconds,
                    "ego_vehicle_id": None,
                    "ego_blueprint": None,
                    "sensors": {
                        "rgb_camera": False,
                        "collision_sensor": False,
                        "lane_invasion_sensor": False,
                        "telemetry": False,
                    },
                    "collision_events": [],
                    "lane_invasion_events": [],
                    "error": self._last_error if self._mode == "carla" else None,
                }
            details["active_simulation_mode"] = self._mode
            return details

    def get_carla_vehicles(self) -> Dict[str, Any]:
        """Return live CARLA world vehicles and blueprints when CARLA is active/connected."""
        with self._lock:
            if not isinstance(self._adapter, CarlaSimulationAdapter) or not self._adapter.is_connected():
                raise SimulationConnectionError(
                    "CARLA simulator is not connected; switch to CARLA mode and connect first."
                )
            return self._adapter.get_vehicles_info()

    def get_carla_telemetry(self) -> VehicleTelemetryResponse:
        """Return real CARLA vehicle telemetry only when active mode is CARLA and connected."""
        with self._lock:
            if not isinstance(self._adapter, CarlaSimulationAdapter) or not self._adapter.is_connected():
                return VehicleTelemetryResponse(
                    available=False,
                    mode="carla",
                    episode=0,
                    step=0,
                    control_source="carla_disconnected",
                    note="CARLA is not connected. Local simulation data is never substituted for CARLA telemetry.",
                )
            return self.get_telemetry()

    def reset_carla(self) -> SimulationStatusResponse:
        """Reset active CARLA episode/actors if currently connected."""
        with self._lock:
            if not isinstance(self._adapter, CarlaSimulationAdapter) or not self._adapter.is_connected():
                raise SimulationConnectionError(
                    "Cannot reset CARLA: CARLA simulator is not connected."
                )
            return self.reset()
