"""Configurable parameters for the Phase 2 autonomous driving simulation engine."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    """Physics, road geometry, and sensor configuration for the local simulator."""

    dt_sec: float = 0.1
    road_length_m: float = 400.0
    num_lanes: int = 3
    lane_width_m: float = 3.5

    start_x_m: float = 15.0
    start_y_m: float = 0.0
    destination_x_m: float = 380.0
    destination_y_m: float = 0.0
    destination_radius_m: float = 8.0

    ego_length_m: float = 4.4
    ego_width_m: float = 2.0
    wheelbase_m: float = 2.7

    max_speed_mps: float = 25.0
    cruise_speed_mps: float = 12.5
    max_accel_mps2: float = 4.0
    max_brake_decel_mps2: float = 6.5
    stop_decel_mps2: float = 9.0
    rolling_drag_mps2: float = 0.35

    max_steer_deg: float = 28.0
    steer_rate_deg_per_sec: float = 90.0

    sensor_range_m: float = 65.0
    detection_corridor_half_width_m: float = 1.65
    max_steps_per_episode: int = 1200

    @property
    def total_road_width_m(self) -> float:
        return self.num_lanes * self.lane_width_m

    @property
    def road_half_width_m(self) -> float:
        return self.total_road_width_m / 2.0
