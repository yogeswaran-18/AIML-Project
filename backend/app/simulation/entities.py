"""Domain entities for road layout, vehicle state, traffic, and obstacles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class ControlAction(str, Enum):
    """Supported high-level discrete vehicle control actions."""

    ACCELERATE = "accelerate"
    BRAKE = "brake"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    MAINTAIN_LANE = "maintain_lane"
    STOP_VEHICLE = "stop_vehicle"


DISCRETE_INDEX_TO_ACTION: Dict[int, ControlAction] = {
    0: ControlAction.TURN_LEFT,
    1: ControlAction.MAINTAIN_LANE,
    2: ControlAction.TURN_RIGHT,
    3: ControlAction.ACCELERATE,
    4: ControlAction.BRAKE,
    5: ControlAction.STOP_VEHICLE,
}


def normalize_action(action: str | int | ControlAction) -> ControlAction:
    """Convert string, enum, or discrete integer action index into ControlAction."""
    if isinstance(action, ControlAction):
        return action
    if isinstance(action, int):
        if action in DISCRETE_INDEX_TO_ACTION:
            return DISCRETE_INDEX_TO_ACTION[action]
        raise ValueError(f"Unsupported discrete action index: {action}")
    cleaned = str(action).strip().lower()
    for member in ControlAction:
        if member.value == cleaned:
            return member
    raise ValueError(
        f"Unsupported vehicle action '{action}'. Expected one of: "
        f"{[m.value for m in ControlAction]}"
    )


@dataclass
class ControlCommand:
    """Low-level longitudinal and steering targets derived from a ControlAction."""

    action: ControlAction
    throttle: float
    brake: float
    target_steer_deg: float


@dataclass
class VehicleState:
    """Physical state of the autonomous ego vehicle."""

    x: float
    y: float
    heading_deg: float
    speed_mps: float
    acceleration_mps2: float
    steering_angle_deg: float
    throttle: float
    brake: float
    distance_travelled_m: float
    length_m: float
    width_m: float
    current_action: str = ControlAction.MAINTAIN_LANE.value

    @property
    def speed_kmh(self) -> float:
        return self.speed_mps * 3.6


@dataclass
class ObstacleEntity:
    """Static obstacle or dynamic traffic vehicle in the simulation world."""

    id: str
    kind: str  # "static_obstacle" | "traffic_vehicle"
    label: str
    x: float
    y: float
    length_m: float
    width_m: float
    speed_mps: float = 0.0
    lane_index: int = 1


@dataclass
class DetectedObstacle:
    """Geometric obstacle detection reading relative to the ego vehicle."""

    id: str
    kind: str
    label: str
    x: float
    y: float
    distance_m: float
    longitudinal_distance_m: float
    lateral_offset_m: float
    in_ego_corridor: bool


@dataclass
class RoadLayout:
    """Multi-lane road geometry, lane markings, start pose, and destination."""

    road_length_m: float
    num_lanes: int
    lane_width_m: float
    left_boundary_y: float
    right_boundary_y: float
    lane_centers_y: List[float]
    lane_markings_y: List[float]
    start_x: float
    start_y: float
    destination_x: float
    destination_y: float
    destination_radius_m: float
