"""Geometric obstacle detection, collision detection, and road boundary checks."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from backend.app.simulation.config import SimulationConfig
from backend.app.simulation.entities import (
    DetectedObstacle,
    ObstacleEntity,
    RoadLayout,
    VehicleState,
)


class GeometricObstacleDetector:
    """Computes forward obstacle distances, collisions, and boundary violations from simulator geometry."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    @staticmethod
    def _to_ego_frame(
        ego: VehicleState, target_x: float, target_y: float
    ) -> Tuple[float, float]:
        """Transform world coordinates into ego-centric (longitudinal_x, lateral_y) frame."""
        rel_x = target_x - ego.x
        rel_y = target_y - ego.y
        heading_rad = math.radians(ego.heading_deg)
        cos_h = math.cos(heading_rad)
        sin_h = math.sin(heading_rad)
        longitudinal = rel_x * cos_h + rel_y * sin_h
        lateral = -rel_x * sin_h + rel_y * cos_h
        return longitudinal, lateral

    def detect_obstacles(
        self, ego: VehicleState, obstacles: Sequence[ObstacleEntity]
    ) -> List[DetectedObstacle]:
        """Detect obstacles in front of the ego vehicle within sensor_range_m."""
        detected: List[DetectedObstacle] = []
        for obs in obstacles:
            longitudinal, lateral = self._to_ego_frame(ego, obs.x, obs.y)
            # Only consider objects ahead of the ego vehicle rear-to-front span
            bumper_gap = longitudinal - (ego.length_m / 2.0 + obs.length_m / 2.0)
            if longitudinal <= 0.0 or bumper_gap > self.config.sensor_range_m:
                continue

            corridor_limit = (
                ego.width_m / 2.0
                + obs.width_m / 2.0
                + 0.25
            )
            in_corridor = abs(lateral) <= corridor_limit
            euclidean_gap = max(
                0.0,
                math.hypot(max(0.0, bumper_gap), max(0.0, abs(lateral) - (ego.width_m + obs.width_m) * 0.25)),
            )

            detected.append(
                DetectedObstacle(
                    id=obs.id,
                    kind=obs.kind,
                    label=obs.label,
                    x=round(obs.x, 3),
                    y=round(obs.y, 3),
                    distance_m=round(euclidean_gap, 3),
                    longitudinal_distance_m=round(max(0.0, bumper_gap), 3),
                    lateral_offset_m=round(lateral, 3),
                    in_ego_corridor=in_corridor,
                )
            )

        detected.sort(key=lambda item: item.distance_m)
        return detected

    def check_road_boundaries(
        self, ego: VehicleState, road: RoadLayout
    ) -> Tuple[bool, bool]:
        """Return (lane_invasion, road_boundary_violation) from vehicle lateral position."""
        half_ego_w = ego.width_m / 2.0
        boundary_violation = (
            (ego.y - half_ego_w) < road.left_boundary_y
            or (ego.y + half_ego_w) > road.right_boundary_y
            or ego.x < 0.0
            or ego.x > road.road_length_m
        )

        # Lane invasion if vehicle body overlaps any interior lane marking
        lane_invasion = boundary_violation or any(
            abs(ego.y - marking_y) < (half_ego_w * 0.65)
            for marking_y in road.lane_markings_y
        )
        return lane_invasion, boundary_violation

    def check_collision(
        self,
        ego: VehicleState,
        obstacles: Sequence[ObstacleEntity],
        road: RoadLayout,
    ) -> Tuple[bool, str, Optional[str]]:
        """Check bounding overlap with obstacles/traffic or severe off-road boundary impact."""
        for obs in obstacles:
            longitudinal, lateral = self._to_ego_frame(ego, obs.x, obs.y)
            half_len = (ego.length_m + obs.length_m) * 0.48
            half_wid = (ego.width_m + obs.width_m) * 0.48
            if abs(longitudinal) <= half_len and abs(lateral) <= half_wid:
                return True, obs.kind, obs.id

        # Severe boundary exit beyond road shoulder barrier (+0.4 m outside road edge)
        if abs(ego.y) + (ego.width_m / 2.0) > road.right_boundary_y + 0.4:
            return True, "road_boundary", "road_edge_barrier"

        return False, "none", None
