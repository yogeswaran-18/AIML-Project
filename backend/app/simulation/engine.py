"""Core autonomous driving simulation engine orchestrating road, physics, traffic, and obstacles."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.app.simulation.config import SimulationConfig
from backend.app.simulation.entities import (
    ControlAction,
    ControlCommand,
    DetectedObstacle,
    ObstacleEntity,
    RoadLayout,
    VehicleState,
    normalize_action,
)
from backend.app.simulation.perception import GeometricObstacleDetector
from backend.app.simulation.physics import VehiclePhysicsModel

logger = logging.getLogger(__name__)


class AutonomousSimulationEngine:
    """Modular 2D multi-lane autonomous driving simulation engine."""

    def __init__(self, config: Optional[SimulationConfig] = None) -> None:
        self.config = config or SimulationConfig()
        self.physics = VehiclePhysicsModel(self.config)
        self.detector = GeometricObstacleDetector(self.config)

        self.road: RoadLayout = self._build_road_layout()
        self.ego: VehicleState = self._build_initial_ego()
        self.static_obstacles: List[ObstacleEntity] = []
        self.traffic_vehicles: List[ObstacleEntity] = []
        self.detected_obstacles: List[DetectedObstacle] = []

        self._pending_command: Optional[ControlCommand] = None
        self._initialized: bool = False
        self._running: bool = False
        self._episode: int = 0
        self._step_count: int = 0
        self._last_reward: float = 0.0
        self._cumulative_reward: float = 0.0
        self._collision: bool = False
        self._collision_type: str = "none"
        self._collided_obstacle_id: Optional[str] = None
        self._lane_invasion: bool = False
        self._road_boundary_violation: bool = False
        self._destination_reached: bool = False
        self._done: bool = False

    def _build_road_layout(self) -> RoadLayout:
        cfg = self.config
        half_w = cfg.road_half_width_m
        lane_centers = [
            round(-half_w + cfg.lane_width_m * (idx + 0.5), 3)
            for idx in range(cfg.num_lanes)
        ]
        lane_markings = [
            round(-half_w + cfg.lane_width_m * idx, 3)
            for idx in range(1, cfg.num_lanes)
        ]
        return RoadLayout(
            road_length_m=cfg.road_length_m,
            num_lanes=cfg.num_lanes,
            lane_width_m=cfg.lane_width_m,
            left_boundary_y=-half_w,
            right_boundary_y=half_w,
            lane_centers_y=lane_centers,
            lane_markings_y=lane_markings,
            start_x=cfg.start_x_m,
            start_y=cfg.start_y_m,
            destination_x=cfg.destination_x_m,
            destination_y=cfg.destination_y_m,
            destination_radius_m=cfg.destination_radius_m,
        )

    def _build_initial_ego(self) -> VehicleState:
        cfg = self.config
        return VehicleState(
            x=cfg.start_x_m,
            y=cfg.start_y_m,
            heading_deg=0.0,
            speed_mps=0.0,
            acceleration_mps2=0.0,
            steering_angle_deg=0.0,
            throttle=0.0,
            brake=0.0,
            distance_travelled_m=0.0,
            length_m=cfg.ego_length_m,
            width_m=cfg.ego_width_m,
            current_action=ControlAction.MAINTAIN_LANE.value,
        )

    def _build_world_entities(self) -> Tuple[List[ObstacleEntity], List[ObstacleEntity]]:
        lanes = self.road.lane_centers_y
        left_y = lanes[0]
        center_y = lanes[1] if len(lanes) > 1 else lanes[0]
        right_y = lanes[-1]

        static_items = [
            ObstacleEntity(
                id="obs_barrier_1",
                kind="static_obstacle",
                label="Construction Cone Cluster",
                x=85.0,
                y=center_y,
                length_m=2.2,
                width_m=1.7,
                speed_mps=0.0,
                lane_index=1,
            ),
            ObstacleEntity(
                id="obs_barrier_2",
                kind="static_obstacle",
                label="Roadwork Barrier",
                x=175.0,
                y=left_y,
                length_m=3.0,
                width_m=1.9,
                speed_mps=0.0,
                lane_index=0,
            ),
            ObstacleEntity(
                id="obs_parked_3",
                kind="static_obstacle",
                label="Stopped Utility Van",
                x=250.0,
                y=right_y,
                length_m=4.6,
                width_m=2.0,
                speed_mps=0.0,
                lane_index=2,
            ),
            ObstacleEntity(
                id="obs_barrier_4",
                kind="static_obstacle",
                label="Lane Closure Barricade",
                x=320.0,
                y=center_y,
                length_m=2.4,
                width_m=1.8,
                speed_mps=0.0,
                lane_index=1,
            ),
        ]

        traffic_items = [
            ObstacleEntity(
                id="traffic_sedan_1",
                kind="traffic_vehicle",
                label="Traffic Sedan",
                x=60.0,
                y=left_y,
                length_m=4.4,
                width_m=1.95,
                speed_mps=7.5,
                lane_index=0,
            ),
            ObstacleEntity(
                id="traffic_suv_2",
                kind="traffic_vehicle",
                label="Traffic SUV",
                x=130.0,
                y=right_y,
                length_m=4.7,
                width_m=2.05,
                speed_mps=8.8,
                lane_index=2,
            ),
            ObstacleEntity(
                id="traffic_truck_3",
                kind="traffic_vehicle",
                label="Delivery Truck",
                x=210.0,
                y=center_y,
                length_m=5.8,
                width_m=2.15,
                speed_mps=6.5,
                lane_index=1,
            ),
        ]
        return static_items, traffic_items

    def _all_obstacles(self) -> List[ObstacleEntity]:
        return [*self.static_obstacles, *self.traffic_vehicles]

    def initialize_simulation(self) -> None:
        """Initialize road layout, entities, physics, and initial geometric detection."""
        self.road = self._build_road_layout()
        self.ego = self._build_initial_ego()
        self.static_obstacles, self.traffic_vehicles = self._build_world_entities()
        self._pending_command = None
        self._step_count = 0
        self._last_reward = 0.0
        self._cumulative_reward = 0.0
        self._collision = False
        self._collision_type = "none"
        self._collided_obstacle_id = None
        self._lane_invasion = False
        self._road_boundary_violation = False
        self._destination_reached = False
        self._done = False
        self._initialized = True
        self.detect_obstacles()
        self.check_collision()
        logger.info(
            "Initialized AutonomousSimulationEngine (lanes=%d, road_length=%.1fm)",
            self.road.num_lanes,
            self.road.road_length_m,
        )

    def start_simulation(self) -> None:
        """Mark the simulation engine active, initializing if needed."""
        if not self._initialized:
            self.initialize_simulation()
        if self._episode == 0:
            self._episode = 1
        self._running = True

    def stop_simulation(self) -> None:
        """Pause/stop simulation execution."""
        self._running = False

    def reset_simulation(self) -> VehicleState:
        """Reset vehicle to starting pose, restore dynamic traffic, and increment episode."""
        self.initialize_simulation()
        self._episode += 1
        return self.ego

    def execute_vehicle_action(self, action: str | int | ControlAction) -> ControlCommand:
        """Queue and translate a discrete/named control action into physical targets."""
        if not self._initialized:
            self.initialize_simulation()
        normalized = normalize_action(action)
        cmd = self.physics.compute_control_inputs(self.ego, normalized, self.road)
        self._pending_command = cmd
        self.ego.current_action = normalized.value
        return cmd

    def _advance_traffic(self) -> None:
        dt = self.config.dt_sec
        for veh in self.traffic_vehicles:
            veh.x += veh.speed_mps * dt
            if veh.x > self.road.road_length_m - 10.0:
                veh.x = 35.0 if abs(self.ego.x - 35.0) > 25.0 else 95.0

    def detect_obstacles(self) -> List[DetectedObstacle]:
        """Compute geometric obstacle positions/distances ahead of the ego vehicle."""
        self.detected_obstacles = self.detector.detect_obstacles(
            self.ego, self._all_obstacles()
        )
        return self.detected_obstacles

    def check_collision(self) -> Tuple[bool, str, Optional[str]]:
        """Check obstacle/traffic collisions and road boundary violations."""
        self._lane_invasion, self._road_boundary_violation = (
            self.detector.check_road_boundaries(self.ego, self.road)
        )
        collided, collision_type, obstacle_id = self.detector.check_collision(
            self.ego, self._all_obstacles(), self.road
        )
        self._collision = collided
        self._collision_type = collision_type
        self._collided_obstacle_id = obstacle_id
        return collided, collision_type, obstacle_id

    def update_vehicle_state(self) -> Dict[str, Any]:
        """Advance physics, traffic, obstacle detection, collision checks, and reward by 1 tick."""
        if not self._initialized:
            self.initialize_simulation()

        cmd = self._pending_command or self.physics.compute_control_inputs(
            self.ego, ControlAction.MAINTAIN_LANE, self.road
        )
        self._pending_command = None

        if not self._done:
            self._advance_traffic()
            self.ego = self.physics.step_vehicle(self.ego, cmd)
            self._step_count += 1

        self.detect_obstacles()
        collided, _, _ = self.check_collision()

        dist_to_dest = math.hypot(
            self.road.destination_x - self.ego.x,
            self.road.destination_y - self.ego.y,
        )
        self._destination_reached = (
            dist_to_dest <= self.road.destination_radius_m
            or (
                self.ego.x >= self.road.destination_x
                and not self._road_boundary_violation
            )
        )

        if collided:
            self.ego.speed_mps = 0.0
            self.ego.acceleration_mps2 = 0.0
            self.ego.throttle = 0.0
            self.ego.brake = 1.0
            reward = -10.0
        elif self._destination_reached:
            reward = 25.0
        else:
            nearest_lane_y = min(
                self.road.lane_centers_y, key=lambda cy: abs(cy - self.ego.y)
            )
            lane_center_dist = abs(self.ego.y - nearest_lane_y)
            speed_ratio = self.ego.speed_mps / max(1.0, self.config.cruise_speed_mps)
            reward = (
                0.6 * min(speed_ratio, 1.2)
                - 0.25 * lane_center_dist
                - (1.5 if self._road_boundary_violation else 0.0)
                - (0.3 if self._lane_invasion else 0.0)
            )

        self._last_reward = reward
        self._cumulative_reward += reward
        self._done = (
            collided
            or self._destination_reached
            or self._step_count >= self.config.max_steps_per_episode
        )

        return self.get_telemetry_dict()

    def step(self, action: str | int | ControlAction) -> Dict[str, Any]:
        """Convenience combined call: execute_vehicle_action(action) then update_vehicle_state()."""
        self.execute_vehicle_action(action)
        return self.update_vehicle_state()

    def suggest_fallback_action(self) -> ControlAction:
        """Deterministic rule controller using geometric obstacle/lane state (NOT CNN perception)."""
        corridor_obstacles = [
            obs for obs in self.detected_obstacles if obs.in_ego_corridor
        ]
        nearest_corridor = corridor_obstacles[0] if corridor_obstacles else None

        if nearest_corridor is not None and nearest_corridor.longitudinal_distance_m < 24.0:
            if nearest_corridor.longitudinal_distance_m < 8.0 and self.ego.speed_mps > 4.0:
                return ControlAction.BRAKE
            # Steer toward an adjacent lane inside road boundaries
            lanes = self.road.lane_centers_y
            if self.ego.y <= lanes[0] + 0.8:
                return ControlAction.TURN_RIGHT
            if self.ego.y >= lanes[-1] - 0.8:
                return ControlAction.TURN_LEFT
            return (
                ControlAction.TURN_LEFT
                if nearest_corridor.lateral_offset_m >= 0.0
                else ControlAction.TURN_RIGHT
            )

        if self._road_boundary_violation:
            return ControlAction.TURN_LEFT if self.ego.y > 0.0 else ControlAction.TURN_RIGHT

        if self.ego.speed_mps < self.config.cruise_speed_mps - 1.5:
            return ControlAction.ACCELERATE

        return ControlAction.MAINTAIN_LANE

    def nearest_obstacle_distance(self) -> Optional[float]:
        if not self.detected_obstacles:
            return None
        return self.detected_obstacles[0].distance_m

    def render_front_frame(self, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """Render a synthetic forward perspective RGB view with multi-lane markings and obstacles."""
        h, w = size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        horizon = h // 2

        img[:horizon, :] = np.array([25, 52, 86], dtype=np.uint8)
        img[horizon:, :] = np.array([32, 64, 42], dtype=np.uint8)

        shift_px = int((-self.ego.y * 12.0) - (self.ego.heading_deg * 1.1))
        top_center = (w // 2) + shift_px // 2
        bot_center = (w // 2) + shift_px

        for row in range(horizon, h):
            t = (row - horizon) / max(1, (h - horizon))
            road_half = int(w * (0.12 + 0.42 * t))
            center = int(top_center + (bot_center - top_center) * t)
            left = max(0, center - road_half)
            right = min(w, center + road_half)
            if right > left:
                img[row, left:right] = np.array([46, 50, 58], dtype=np.uint8)
                edge_w = max(1, int(2 * t) + 1)
                img[row, left : min(w, left + edge_w)] = np.array([235, 235, 235], dtype=np.uint8)
                img[row, max(0, right - edge_w) : right] = np.array([235, 235, 235], dtype=np.uint8)

                # Two dashed lane dividers for 3 lanes
                if ((row + int(self.ego.x * 2)) // 10) % 2 == 0:
                    lane_div_offset = int(road_half / 3.0)
                    for div_x in (center - lane_div_offset, center + lane_div_offset):
                        if left < div_x < right:
                            d_l = max(left, div_x - 1)
                            d_r = min(right, div_x + 2)
                            img[row, d_l:d_r] = np.array([245, 196, 48], dtype=np.uint8)

        # Draw upcoming detected obstacles in perspective
        for obs in reversed(self.detected_obstacles[:5]):
            dist = max(1.0, obs.longitudinal_distance_m)
            depth_t = max(0.05, min(1.0, 1.0 - (dist / self.config.sensor_range_m)))
            cy = int(horizon + (h - horizon) * (0.12 + 0.78 * (depth_t ** 1.4)))
            cx = int((w // 2) + (obs.lateral_offset_m * (10.0 + 18.0 * depth_t)))
            box_w = max(4, int(10 + 26 * depth_t))
            box_h = max(4, int(8 + 20 * depth_t))
            x0, x1 = max(0, cx - box_w // 2), min(w, cx + box_w // 2)
            y0, y1 = max(horizon, cy - box_h), min(h, cy)
            if x1 > x0 and y1 > y0:
                color = (
                    np.array([244, 63, 94], dtype=np.uint8)
                    if obs.kind == "static_obstacle"
                    else np.array([56, 189, 248], dtype=np.uint8)
                )
                img[y0:y1, x0:x1] = color

        return img

    def get_environment_snapshot(self) -> Dict[str, Any]:
        """Return full world geometry and obstacle detections for API & frontend 2D canvas."""
        return {
            "detection_source": "geometric_simulator_state",
            "road": {
                "road_length_m": self.road.road_length_m,
                "num_lanes": self.road.num_lanes,
                "lane_width_m": self.road.lane_width_m,
                "left_boundary_y": self.road.left_boundary_y,
                "right_boundary_y": self.road.right_boundary_y,
                "lane_centers_y": self.road.lane_centers_y,
                "lane_markings_y": self.road.lane_markings_y,
                "start_position": {"x": self.road.start_x, "y": self.road.start_y},
                "destination": {
                    "x": self.road.destination_x,
                    "y": self.road.destination_y,
                    "radius_m": self.road.destination_radius_m,
                },
            },
            "ego_vehicle": {
                "x": round(self.ego.x, 3),
                "y": round(self.ego.y, 3),
                "heading_deg": round(self.ego.heading_deg, 2),
                "speed_mps": round(self.ego.speed_mps, 3),
                "speed_kmh": round(self.ego.speed_kmh, 2),
                "acceleration_mps2": round(self.ego.acceleration_mps2, 3),
                "steering_angle_deg": round(self.ego.steering_angle_deg, 2),
                "length_m": self.ego.length_m,
                "width_m": self.ego.width_m,
                "distance_travelled_m": round(self.ego.distance_travelled_m, 2),
                "current_action": self.ego.current_action,
            },
            "static_obstacles": [
                {
                    "id": o.id,
                    "kind": o.kind,
                    "label": o.label,
                    "x": round(o.x, 2),
                    "y": round(o.y, 2),
                    "length_m": o.length_m,
                    "width_m": o.width_m,
                    "lane_index": o.lane_index,
                }
                for o in self.static_obstacles
            ],
            "traffic_vehicles": [
                {
                    "id": v.id,
                    "kind": v.kind,
                    "label": v.label,
                    "x": round(v.x, 2),
                    "y": round(v.y, 2),
                    "length_m": v.length_m,
                    "width_m": v.width_m,
                    "speed_mps": round(v.speed_mps, 2),
                    "lane_index": v.lane_index,
                }
                for v in self.traffic_vehicles
            ],
            "detected_obstacles": [
                {
                    "id": d.id,
                    "kind": d.kind,
                    "label": d.label,
                    "x": d.x,
                    "y": d.y,
                    "distance_m": d.distance_m,
                    "longitudinal_distance_m": d.longitudinal_distance_m,
                    "lateral_offset_m": d.lateral_offset_m,
                    "in_ego_corridor": d.in_ego_corridor,
                }
                for d in self.detected_obstacles
            ],
            "nearest_obstacle_distance_m": self.nearest_obstacle_distance(),
            "obstacles_in_front_count": len(self.detected_obstacles),
            "collision": self._collision,
            "collision_type": self._collision_type,
            "collided_obstacle_id": self._collided_obstacle_id,
            "lane_invasion": self._lane_invasion,
            "road_boundary_violation": self._road_boundary_violation,
            "destination_reached": self._destination_reached,
        }

    def get_telemetry_dict(self) -> Dict[str, Any]:
        """Return telemetry dictionary consumed by adapters, REST API, and SSE stream."""
        nearest_lane_y = min(
            self.road.lane_centers_y, key=lambda cy: abs(cy - self.ego.y)
        )
        dest_dist = math.hypot(
            self.road.destination_x - self.ego.x,
            self.road.destination_y - self.ego.y,
        )
        return {
            "episode": self._episode,
            "step": self._step_count,
            "speed_mps": round(self.ego.speed_mps, 3),
            "speed_kmh": round(self.ego.speed_kmh, 2),
            "acceleration_mps2": round(self.ego.acceleration_mps2, 3),
            "steering_angle_deg": round(self.ego.steering_angle_deg, 2),
            "steer": round(self.ego.steering_angle_deg / self.config.max_steer_deg, 3),
            "throttle": round(self.ego.throttle, 3),
            "brake": round(self.ego.brake, 3),
            "lane_offset_m": round(self.ego.y - nearest_lane_y, 3),
            "heading_deg": round(self.ego.heading_deg, 2),
            "x": round(self.ego.x, 3),
            "y": round(self.ego.y, 3),
            "distance_travelled_m": round(self.ego.distance_travelled_m, 3),
            "destination_distance_m": round(dest_dist, 2),
            "destination_reached": self._destination_reached,
            "nearest_obstacle_distance_m": self.nearest_obstacle_distance(),
            "obstacles_in_front_count": len(self.detected_obstacles),
            "collision": self._collision,
            "collision_type": self._collision_type,
            "lane_invasion": self._lane_invasion,
            "road_boundary_violation": self._road_boundary_violation,
            "reward": round(self._last_reward, 4),
            "cumulative_reward": round(self._cumulative_reward, 4),
            "done": self._done,
            "current_action": self.ego.current_action,
            "dt_sec": self.config.dt_sec,
        }
