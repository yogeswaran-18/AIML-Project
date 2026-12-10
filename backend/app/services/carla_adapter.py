"""Official CARLA simulator adapter and wrapper for the existing carla_env/env.py stub."""

from __future__ import annotations

import importlib.util
import logging
import math
import queue
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.app.core.config import ensure_repo_root_on_path
from backend.app.core.exceptions import SimulationConnectionError, SimulationStateError
from backend.app.services.local_fallback_adapter import _encode_rgb_png_data_url
from backend.app.services.simulation_adapter import (
    BaseSimulationAdapter,
    SimulationStepResult,
    utc_now_iso,
)
from backend.app.simulation.entities import ControlAction, normalize_action

logger = logging.getLogger(__name__)


def is_carla_sdk_installed() -> bool:
    """Return True only if the real 'carla' Python SDK is importable."""
    return importlib.util.find_spec("carla") is not None


def control_action_to_carla_params(action: int | str) -> Dict[str, Any]:
    """Convert discrete DQN integer action or ControlAction string into CARLA control params."""
    if isinstance(action, int):
        int_map = {
            0: ControlAction.TURN_LEFT,
            1: ControlAction.MAINTAIN_LANE,
            2: ControlAction.TURN_RIGHT,
        }
        normalized = int_map.get(action, ControlAction.MAINTAIN_LANE)
    else:
        normalized = normalize_action(action)

    mapping = {
        ControlAction.TURN_LEFT: {
            "throttle": 0.45,
            "steer": -0.35,
            "brake": 0.0,
            "hand_brake": False,
        },
        ControlAction.MAINTAIN_LANE: {
            "throttle": 0.50,
            "steer": 0.0,
            "brake": 0.0,
            "hand_brake": False,
        },
        ControlAction.TURN_RIGHT: {
            "throttle": 0.45,
            "steer": 0.35,
            "brake": 0.0,
            "hand_brake": False,
        },
        ControlAction.ACCELERATE: {
            "throttle": 0.75,
            "steer": 0.0,
            "brake": 0.0,
            "hand_brake": False,
        },
        ControlAction.BRAKE: {
            "throttle": 0.0,
            "steer": 0.0,
            "brake": 0.65,
            "hand_brake": False,
        },
        ControlAction.STOP_VEHICLE: {
            "throttle": 0.0,
            "steer": 0.0,
            "brake": 1.0,
            "hand_brake": True,
        },
    }
    params = dict(mapping[normalized])
    params["action_name"] = normalized.value
    return params


class CarlaSimulationAdapter(BaseSimulationAdapter):
    """Official CARLA Python API simulator adapter. Never fabricates connections or sensor data."""

    mode = "carla"
    mode_description = (
        "Real CARLA Simulator Server (official carla Python API + RGB/Collision/Lane sensors)"
    )

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        timeout_sec: float = 2.0,
        map_name: str = "Town01",
        vehicle_filter: str = "vehicle.tesla.model3",
        synchronous_mode: bool = True,
        fixed_delta_seconds: float = 0.05,
        image_size: Tuple[int, int] = (224, 224),
        max_episode_steps: int = 300,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec
        self.requested_map = map_name
        self.vehicle_filter = vehicle_filter
        self.synchronous_mode = synchronous_mode
        self.fixed_delta_seconds = fixed_delta_seconds
        self.height, self.width = image_size
        self.max_episode_steps = max_episode_steps

        self._carla: Any = None
        self._client: Any = None
        self._world: Any = None
        self._original_settings: Any = None
        self._ego_vehicle: Any = None
        self._camera_sensor: Any = None
        self._collision_sensor: Any = None
        self._lane_sensor: Any = None

        self._lock = threading.RLock()
        self._connected = False
        self._server_version: Optional[str] = None
        self._active_map: Optional[str] = None
        self._available_maps: List[str] = []
        self._ego_blueprint_id: Optional[str] = None
        self._episode = 0
        self._step = 0
        self._cumulative_reward = 0.0
        self._distance_travelled_m = 0.0
        self._prev_location: Optional[Tuple[float, float]] = None

        self._frame_queue: queue.Queue[Tuple[int, np.ndarray]] = queue.Queue(maxsize=4)
        self._latest_frame: Optional[np.ndarray] = None
        self._collision_detected = False
        self._collision_type = "none"
        self._collision_events: List[Dict[str, Any]] = []
        self._lane_invasion_detected = False
        self._lane_invasion_events: List[Dict[str, Any]] = []
        self._latest_telemetry: Optional[Dict[str, Any]] = None
        self._last_error: Optional[str] = None

    @staticmethod
    def _clear_queue(q: queue.Queue[Any]) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _resolve_target_map(self, available_maps: List[str], requested: Optional[str]) -> Optional[str]:
        if not requested:
            return None
        req_lower = requested.strip().lower()
        for m in available_maps:
            short = m.split("/")[-1].lower()
            if m.lower() == req_lower or short == req_lower:
                return m
        raise SimulationStateError(
            f"Invalid CARLA map '{requested}'. Available maps: {available_maps}"
        )

    def connect(self) -> None:
        with self._lock:
            if not is_carla_sdk_installed():
                self._connected = False
                self._last_error = "CARLA Python SDK ('carla') is not installed."
                raise SimulationConnectionError(
                    "CARLA Python SDK ('carla') is not installed in this Python environment. "
                    "Install a CARLA wheel matching your CARLA server version, or select 'local_fallback'."
                )

            import carla  # type: ignore[import-not-found]

            try:
                client = carla.Client(self.host, self.port)
                client.set_timeout(self.timeout_sec)
                server_version = str(client.get_server_version())
                available_maps = [str(m) for m in client.get_available_maps()]
                world = client.get_world()
                current_map_name = str(world.get_map().name)

                target_map = self._resolve_target_map(available_maps, self.requested_map)
                if target_map and target_map.split("/")[-1].lower() != current_map_name.split("/")[-1].lower():
                    world = client.load_world(target_map)
                    current_map_name = str(world.get_map().name)

                original_settings = world.get_settings()
                sim_settings = world.get_settings()
                sim_settings.synchronous_mode = self.synchronous_mode
                sim_settings.fixed_delta_seconds = (
                    self.fixed_delta_seconds if self.synchronous_mode else None
                )
                world.apply_settings(sim_settings)
            except SimulationStateError:
                self._connected = False
                raise
            except Exception as exc:
                self._connected = False
                self._client = None
                self._world = None
                self._last_error = f"{type(exc).__name__}: {exc}"
                raise SimulationConnectionError(
                    f"Failed to connect/configure CARLA server at {self.host}:{self.port}: {exc}"
                ) from exc

            self._carla = carla
            self._client = client
            self._world = world
            self._original_settings = original_settings
            self._server_version = server_version
            self._available_maps = available_maps
            self._active_map = current_map_name
            self._connected = True
            self._last_error = None
            logger.info(
                "Connected to CARLA %s (%s:%s, map=%s, sync=%s)",
                server_version,
                self.host,
                self.port,
                current_map_name,
                self.synchronous_mode,
            )

    def _cleanup_actors(self) -> None:
        sensors = [self._camera_sensor, self._collision_sensor, self._lane_sensor]
        for sensor in sensors:
            if sensor is not None:
                try:
                    sensor.stop()
                except Exception:
                    pass
                try:
                    sensor.destroy()
                except Exception:
                    pass
        self._camera_sensor = None
        self._collision_sensor = None
        self._lane_sensor = None

        if self._ego_vehicle is not None:
            try:
                self._ego_vehicle.destroy()
            except Exception:
                pass
        self._ego_vehicle = None
        self._clear_queue(self._frame_queue)
        self._latest_frame = None

    def disconnect(self) -> None:
        with self._lock:
            self._cleanup_actors()
            if self._world is not None and self._original_settings is not None:
                try:
                    self._world.apply_settings(self._original_settings)
                except Exception:
                    pass
            self._original_settings = None
            self._client = None
            self._world = None
            self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self._world is not None

    def _on_rgb_image(self, image: Any) -> None:
        try:
            raw = np.frombuffer(image.raw_data, dtype=np.uint8)
            expected = int(image.height) * int(image.width) * 4
            if raw.size != expected:
                return
            rgba = raw.reshape((int(image.height), int(image.width), 4))
            rgb = rgba[:, :, :3][:, :, ::-1].copy()
            while self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    break
            self._frame_queue.put_nowait((int(image.frame), rgb))
        except Exception as exc:
            logger.warning("CARLA RGB callback failed: %s", exc)

    def _on_collision(self, event: Any) -> None:
        other = getattr(event, "other_actor", None)
        other_type = str(getattr(other, "type_id", "unknown"))
        impulse = getattr(event, "normal_impulse", None)
        impulse_mag = (
            round(
                math.sqrt(
                    float(impulse.x) ** 2 + float(impulse.y) ** 2 + float(impulse.z) ** 2
                ),
                3,
            )
            if impulse is not None
            else None
        )
        self._collision_detected = True
        self._collision_type = f"carla_{other_type}"
        self._collision_events.append(
            {
                "frame": int(getattr(event, "frame", 0)),
                "other_actor": other_type,
                "impulse_magnitude": impulse_mag,
                "timestamp": utc_now_iso(),
            }
        )
        self._collision_events = self._collision_events[-25:]

    def _on_lane_invasion(self, event: Any) -> None:
        markings = [
            str(getattr(m, "type", "unknown"))
            for m in getattr(event, "crossed_lane_markings", [])
        ]
        self._lane_invasion_detected = True
        self._lane_invasion_events.append(
            {
                "frame": int(getattr(event, "frame", 0)),
                "crossed_markings": markings,
                "timestamp": utc_now_iso(),
            }
        )
        self._lane_invasion_events = self._lane_invasion_events[-25:]

    def _spawn_ego_and_sensors(self) -> int:
        if not self.is_connected():
            raise SimulationConnectionError("CARLA server is not connected.")

        carla = self._carla
        world = self._world
        self._cleanup_actors()

        bp_lib = world.get_blueprint_library()
        vehicle_bps = bp_lib.filter(self.vehicle_filter)
        if not vehicle_bps:
            vehicle_bps = bp_lib.filter("vehicle.*")
        if not vehicle_bps:
            raise SimulationConnectionError(
                f"No CARLA vehicle blueprints matched filter '{self.vehicle_filter}'."
            )
        vehicle_bp = vehicle_bps[0]
        self._ego_blueprint_id = str(vehicle_bp.id)

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise SimulationConnectionError(
                f"CARLA map '{self._active_map}' returned zero vehicle spawn points."
            )

        ego = None
        for sp in spawn_points[:10]:
            ego = world.try_spawn_actor(vehicle_bp, sp)
            if ego is not None:
                break
        if ego is None:
            raise SimulationConnectionError(
                "Failed to spawn ego vehicle in CARLA at available spawn points."
            )
        self._ego_vehicle = ego

        try:
            cam_bp = bp_lib.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", str(self.width))
            cam_bp.set_attribute("image_size_y", str(self.height))
            cam_bp.set_attribute("fov", "90")
            cam_tf = carla.Transform(carla.Location(x=1.6, z=1.5))
            cam_sensor = world.spawn_actor(cam_bp, cam_tf, attach_to=ego)
            cam_sensor.listen(self._on_rgb_image)
            self._camera_sensor = cam_sensor

            col_bp = bp_lib.find("sensor.other.collision")
            col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
            col_sensor.listen(self._on_collision)
            self._collision_sensor = col_sensor

            lane_bp = bp_lib.find("sensor.other.lane_invasion")
            lane_sensor = world.spawn_actor(lane_bp, carla.Transform(), attach_to=ego)
            lane_sensor.listen(self._on_lane_invasion)
            self._lane_sensor = lane_sensor
        except Exception as exc:
            self._cleanup_actors()
            raise SimulationConnectionError(
                f"CARLA sensor creation failed: {exc}"
            ) from exc

        frame_id = self._tick_world()
        return frame_id

    def _tick_world(self) -> int:
        try:
            if self.synchronous_mode:
                return int(self._world.tick())
            snapshot = self._world.wait_for_tick(self.timeout_sec)
            return int(snapshot.frame)
        except Exception as exc:
            self._last_error = f"CARLA tick/connection error: {exc}"
            self._connected = False
            raise SimulationConnectionError(
                f"Lost CARLA connection during simulation tick: {exc}"
            ) from exc

    def _read_camera_frame(self, target_frame: int) -> np.ndarray:
        deadline = self.timeout_sec
        try:
            while True:
                frame_id, rgb = self._frame_queue.get(timeout=deadline)
                self._latest_frame = rgb
                if not self.synchronous_mode or frame_id >= target_frame:
                    return rgb
        except queue.Empty:
            if self._latest_frame is not None:
                return self._latest_frame
            raise SimulationConnectionError(
                "CARLA RGB camera sensor timed out without producing a valid frame."
            )

    def _read_ego_telemetry(
        self,
        frame_rgb: np.ndarray,
        reward: float,
        done: bool,
        action_name: str,
        control_source: str,
    ) -> Dict[str, Any]:
        ego = self._ego_vehicle
        transform = ego.get_transform()
        vel = ego.get_velocity()
        acc = ego.get_acceleration()
        ctrl = ego.get_control()
        snapshot = self._world.get_snapshot()

        speed_mps = math.sqrt(float(vel.x) ** 2 + float(vel.y) ** 2 + float(vel.z) ** 2)
        speed_kmh = speed_mps * 3.6
        accel_mps2 = math.sqrt(float(acc.x) ** 2 + float(acc.y) ** 2 + float(acc.z) ** 2)

        x = float(transform.location.x)
        y = float(transform.location.y)
        if self._prev_location is not None:
            self._distance_travelled_m += math.hypot(
                x - self._prev_location[0], y - self._prev_location[1]
            )
        self._prev_location = (x, y)

        preview_source = frame_rgb[::2, ::2] if frame_rgb.shape[0] >= 224 else frame_rgb
        preview_url = _encode_rgb_png_data_url(preview_source)
        carla_ts = float(snapshot.timestamp.elapsed_seconds) if snapshot else None

        return {
            "mode": self.mode,
            "episode": self._episode,
            "step": self._step,
            "timestamp": utc_now_iso(),
            "carla_timestamp_sec": round(carla_ts, 3) if carla_ts is not None else None,
            "speed_mps": round(speed_mps, 3),
            "speed_kmh": round(speed_kmh, 2),
            "acceleration_mps2": round(accel_mps2, 3),
            "steering_angle_deg": round(float(ctrl.steer) * 35.0, 2),
            "steer": round(float(ctrl.steer), 3),
            "throttle": round(float(ctrl.throttle), 3),
            "brake": round(float(ctrl.brake), 3),
            "lane_offset_m": None,
            "heading_deg": round(float(transform.rotation.yaw), 2),
            "x": round(x, 3),
            "y": round(y, 3),
            "distance_travelled_m": round(self._distance_travelled_m, 3),
            "destination_distance_m": None,
            "destination_reached": False,
            "nearest_obstacle_distance_m": None,
            "obstacles_in_front_count": 0,
            "collision": self._collision_detected,
            "collision_type": self._collision_type,
            "lane_invasion": self._lane_invasion_detected,
            "road_boundary_violation": self._lane_invasion_detected,
            "reward": round(float(reward), 4),
            "cumulative_reward": round(self._cumulative_reward, 4),
            "done": bool(done),
            "current_action": action_name,
            "dt_sec": self.fixed_delta_seconds,
            "control_source": control_source,
            "frame_preview_data_url": preview_url,
            "note": (
                f"Live CARLA telemetry & sensors ({self._active_map}, "
                f"ego={self._ego_blueprint_id})."
            ),
        }

    def reset(self) -> SimulationStepResult:
        with self._lock:
            if not self.is_connected():
                raise SimulationConnectionError("CARLA adapter is not connected.")

            self._collision_detected = False
            self._collision_type = "none"
            self._lane_invasion_detected = False
            self._episode += 1
            self._step = 0
            self._cumulative_reward = 0.0
            self._distance_travelled_m = 0.0
            self._prev_location = None

            frame_id = self._spawn_ego_and_sensors()
            rgb = self._read_camera_frame(frame_id)
            telemetry = self._read_ego_telemetry(
                frame_rgb=rgb,
                reward=0.0,
                done=False,
                action_name="reset",
                control_source="carla_reset",
            )
            self._latest_telemetry = telemetry
            return SimulationStepResult(
                observation=rgb, reward=0.0, done=False, telemetry=telemetry
            )

    def emergency_stop(self) -> None:
        """Send maximum brake + hand_brake directly to spawned CARLA vehicle."""
        with self._lock:
            if self._ego_vehicle is not None and self._carla is not None:
                try:
                    self._ego_vehicle.apply_control(
                        self._carla.VehicleControl(
                            throttle=0.0, steer=0.0, brake=1.0, hand_brake=True
                        )
                    )
                except Exception:
                    pass

    def step(
        self, action: int | str, control_source: str = "none"
    ) -> SimulationStepResult:
        with self._lock:
            if not self.is_connected() or self._ego_vehicle is None:
                raise SimulationConnectionError(
                    "CARLA adapter is disconnected or ego vehicle is not spawned."
                )

            self._lane_invasion_detected = False
            params = control_action_to_carla_params(action)
            try:
                ctrl = self._carla.VehicleControl(
                    throttle=params["throttle"],
                    steer=params["steer"],
                    brake=params["brake"],
                    hand_brake=params["hand_brake"],
                )
                self._ego_vehicle.apply_control(ctrl)
            except Exception as exc:
                self._connected = False
                raise SimulationConnectionError(
                    f"Failed to apply CARLA vehicle control: {exc}"
                ) from exc

            frame_id = self._tick_world()
            rgb = self._read_camera_frame(frame_id)
            self._step += 1

            vel = self._ego_vehicle.get_velocity()
            speed_mps = math.sqrt(float(vel.x) ** 2 + float(vel.y) ** 2 + float(vel.z) ** 2)
            if self._collision_detected:
                reward = -10.0
            else:
                reward = (0.6 * min(speed_mps / 12.0, 1.2)) - (
                    0.3 if self._lane_invasion_detected else 0.0
                )

            self._cumulative_reward += reward
            done = bool(
                self._collision_detected or self._step >= self.max_episode_steps
            )

            telemetry = self._read_ego_telemetry(
                frame_rgb=rgb,
                reward=reward,
                done=done,
                action_name=params["action_name"],
                control_source=control_source,
            )
            self._latest_telemetry = telemetry
            return SimulationStepResult(
                observation=rgb, reward=float(reward), done=done, telemetry=telemetry
            )

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        return self._latest_telemetry

    def get_status_details(self) -> Dict[str, Any]:
        with self._lock:
            connected = self.is_connected()
            return {
                "carla_sdk_installed": is_carla_sdk_installed(),
                "connected": connected,
                "host": self.host,
                "port": self.port,
                "server_version": self._server_version if connected else None,
                "map_name": self._active_map if connected else None,
                "requested_map": self.requested_map,
                "available_maps": list(self._available_maps) if connected else [],
                "synchronous_mode": self.synchronous_mode,
                "fixed_delta_seconds": self.fixed_delta_seconds,
                "ego_vehicle_id": (
                    int(self._ego_vehicle.id)
                    if connected and self._ego_vehicle is not None
                    else None
                ),
                "ego_blueprint": self._ego_blueprint_id if connected else None,
                "sensors": {
                    "rgb_camera": bool(connected and self._camera_sensor is not None),
                    "collision_sensor": bool(connected and self._collision_sensor is not None),
                    "lane_invasion_sensor": bool(connected and self._lane_sensor is not None),
                    "telemetry": bool(connected and self._ego_vehicle is not None),
                },
                "collision_events": list(self._collision_events) if connected else [],
                "lane_invasion_events": list(self._lane_invasion_events) if connected else [],
                "error": self._last_error,
            }

    def get_vehicles_info(self) -> Dict[str, Any]:
        with self._lock:
            if not self.is_connected():
                raise SimulationConnectionError(
                    "CARLA server is not connected; cannot inspect CARLA vehicles."
                )
            actors = self._world.get_actors().filter("vehicle.*")
            vehicles = []
            for actor in actors:
                tf = actor.get_transform()
                vel = actor.get_velocity()
                speed_mps = math.sqrt(float(vel.x) ** 2 + float(vel.y) ** 2 + float(vel.z) ** 2)
                vehicles.append(
                    {
                        "id": int(actor.id),
                        "type_id": str(actor.type_id),
                        "is_ego": bool(
                            self._ego_vehicle is not None and int(actor.id) == int(self._ego_vehicle.id)
                        ),
                        "x": round(float(tf.location.x), 3),
                        "y": round(float(tf.location.y), 3),
                        "z": round(float(tf.location.z), 3),
                        "heading_deg": round(float(tf.rotation.yaw), 2),
                        "speed_kmh": round(speed_mps * 3.6, 2),
                    }
                )
            bp_ids = [str(bp.id) for bp in self._world.get_blueprint_library().filter("vehicle.*")[:25]]
            return {
                "connected": True,
                "ego_vehicle_id": int(self._ego_vehicle.id) if self._ego_vehicle is not None else None,
                "spawned_vehicles": vehicles,
                "available_blueprints": bp_ids,
            }


class ExistingCarEnvAdapter(BaseSimulationAdapter):
    """Adapter directly wrapping the untouched carla_env/env.py CarEnv class."""

    mode = "existing_car_env"
    mode_description = (
        "Existing carla_env/env.py CarEnv wrapper (synthetic random-noise environment stub)"
    )

    def __init__(self) -> None:
        self._env: Any = None
        self._connected = False
        self._episode = 0
        self._step = 0
        self._cumulative_reward = 0.0
        self._latest_telemetry: Optional[Dict[str, Any]] = None

    def connect(self) -> None:
        ensure_repo_root_on_path()
        from carla_env.env import CarEnv  # untouched existing module

        self._env = CarEnv()
        self._connected = True
        self._episode = 0
        self._step = 0
        self._cumulative_reward = 0.0
        logger.info("Initialized ExistingCarEnvAdapter wrapping carla_env.env.CarEnv")

    def disconnect(self) -> None:
        self._env = None
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self._env is not None

    @staticmethod
    def _to_car_env_int(action: int | str) -> int:
        if isinstance(action, int):
            return action
        normalized = normalize_action(action)
        mapping = {
            ControlAction.TURN_LEFT: 0,
            ControlAction.MAINTAIN_LANE: 1,
            ControlAction.ACCELERATE: 1,
            ControlAction.TURN_RIGHT: 2,
            ControlAction.BRAKE: 0,
            ControlAction.STOP_VEHICLE: 0,
        }
        return mapping.get(normalized, 1)

    def reset(self) -> SimulationStepResult:
        if not self.is_connected():
            self.connect()
        obs = np.asarray(self._env.reset(), dtype=np.float32)
        self._episode += 1
        self._step = 0
        self._cumulative_reward = 0.0
        telemetry = {
            "mode": self.mode,
            "episode": self._episode,
            "step": self._step,
            "timestamp": utc_now_iso(),
            "speed_mps": None,
            "speed_kmh": None,
            "acceleration_mps2": None,
            "steering_angle_deg": None,
            "steer": None,
            "throttle": None,
            "brake": None,
            "lane_offset_m": None,
            "heading_deg": None,
            "x": None,
            "y": None,
            "distance_travelled_m": None,
            "destination_distance_m": None,
            "destination_reached": False,
            "nearest_obstacle_distance_m": None,
            "obstacles_in_front_count": 0,
            "collision": False,
            "collision_type": "none",
            "lane_invasion": False,
            "road_boundary_violation": False,
            "reward": 0.0,
            "cumulative_reward": 0.0,
            "done": False,
            "current_action": "reset",
            "control_source": "reset",
            "note": (
                "Generated by untouched carla_env/env.py CarEnv (random noise observation; "
                "physical kinematics are not simulated in this stub)."
            ),
        }
        self._latest_telemetry = telemetry
        return SimulationStepResult(observation=obs, reward=0.0, done=False, telemetry=telemetry)

    def step(
        self, action: int | str, control_source: str = "none"
    ) -> SimulationStepResult:
        if not self.is_connected():
            self.connect()
        discrete_action = self._to_car_env_int(action)
        next_obs, reward, done = self._env.step(discrete_action)
        obs = np.asarray(next_obs, dtype=np.float32)
        self._step += 1
        self._cumulative_reward += float(reward)
        telemetry = {
            "mode": self.mode,
            "episode": self._episode,
            "step": self._step,
            "timestamp": utc_now_iso(),
            "speed_mps": None,
            "speed_kmh": None,
            "acceleration_mps2": None,
            "steering_angle_deg": None,
            "steer": None,
            "throttle": None,
            "brake": None,
            "lane_offset_m": None,
            "heading_deg": None,
            "x": None,
            "y": None,
            "distance_travelled_m": None,
            "destination_distance_m": None,
            "destination_reached": False,
            "nearest_obstacle_distance_m": None,
            "obstacles_in_front_count": 0,
            "collision": False,
            "collision_type": "none",
            "lane_invasion": False,
            "road_boundary_violation": False,
            "reward": round(float(reward), 4),
            "cumulative_reward": round(self._cumulative_reward, 4),
            "done": bool(done),
            "current_action": str(action),
            "control_source": control_source,
            "note": (
                "Step executed via untouched carla_env/env.py CarEnv "
                "(reward=1 if action==1 else -0.1; no vehicle physics)."
            ),
        }
        self._latest_telemetry = telemetry
        return SimulationStepResult(
            observation=obs, reward=float(reward), done=bool(done), telemetry=telemetry
        )

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        return self._latest_telemetry
