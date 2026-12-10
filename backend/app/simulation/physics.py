"""Vehicle kinematics and longitudinal/lateral physics updates."""

from __future__ import annotations

import math

from backend.app.simulation.config import SimulationConfig
from backend.app.simulation.entities import (
    ControlAction,
    ControlCommand,
    RoadLayout,
    VehicleState,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _wrap_angle_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


class VehiclePhysicsModel:
    """2D kinematic bicycle + longitudinal acceleration/braking model."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def compute_control_inputs(
        self, state: VehicleState, action: ControlAction, road: RoadLayout
    ) -> ControlCommand:
        """Translate a high-level driving action into throttle, brake, and steering targets."""
        if action == ControlAction.ACCELERATE:
            return ControlCommand(
                action=action,
                throttle=0.80,
                brake=0.0,
                target_steer_deg=0.0,
            )

        if action == ControlAction.BRAKE:
            return ControlCommand(
                action=action,
                throttle=0.0,
                brake=0.85,
                target_steer_deg=0.0,
            )

        if action == ControlAction.STOP_VEHICLE:
            return ControlCommand(
                action=action,
                throttle=0.0,
                brake=1.0,
                target_steer_deg=0.0,
            )

        if action == ControlAction.TURN_LEFT:
            # Negative steer/heading rotates toward -y (left lane)
            cruise_throttle = 0.28 if state.speed_mps > 0.1 else 0.0
            return ControlCommand(
                action=action,
                throttle=cruise_throttle,
                brake=0.0,
                target_steer_deg=-18.0,
            )

        if action == ControlAction.TURN_RIGHT:
            # Positive steer/heading rotates toward +y (right lane)
            cruise_throttle = 0.28 if state.speed_mps > 0.1 else 0.0
            return ControlCommand(
                action=action,
                throttle=cruise_throttle,
                brake=0.0,
                target_steer_deg=18.0,
            )

        # ControlAction.MAINTAIN_LANE
        nearest_lane_y = min(road.lane_centers_y, key=lambda cy: abs(cy - state.y))
        lateral_error = nearest_lane_y - state.y
        target_steer = _clamp(
            lateral_error * 7.5 - state.heading_deg * 0.65,
            -16.0,
            16.0,
        )
        if state.speed_mps < self.config.cruise_speed_mps - 0.5:
            throttle = 0.45
        elif state.speed_mps > self.config.cruise_speed_mps + 1.0:
            throttle = 0.05
        else:
            throttle = 0.18

        return ControlCommand(
            action=action,
            throttle=throttle,
            brake=0.0,
            target_steer_deg=target_steer,
        )

    def step_vehicle(self, state: VehicleState, cmd: ControlCommand) -> VehicleState:
        """Advance vehicle kinematics over one fixed simulation time step (dt_sec)."""
        dt = self.config.dt_sec

        max_steer_delta = self.config.steer_rate_deg_per_sec * dt
        steer_diff = cmd.target_steer_deg - state.steering_angle_deg
        steer_step = _clamp(steer_diff, -max_steer_delta, max_steer_delta)
        new_steer_deg = _clamp(
            state.steering_angle_deg + steer_step,
            -self.config.max_steer_deg,
            self.config.max_steer_deg,
        )

        if cmd.action == ControlAction.STOP_VEHICLE:
            raw_accel = -self.config.stop_decel_mps2 if state.speed_mps > 0.0 else 0.0
        else:
            drag = self.config.rolling_drag_mps2 if state.speed_mps > 0.0 else 0.0
            raw_accel = (
                cmd.throttle * self.config.max_accel_mps2
                - cmd.brake * self.config.max_brake_decel_mps2
                - drag
            )

        new_speed = _clamp(
            state.speed_mps + raw_accel * dt,
            0.0,
            self.config.max_speed_mps,
        )
        effective_accel = (new_speed - state.speed_mps) / dt if dt > 0 else 0.0
        avg_speed = 0.5 * (state.speed_mps + new_speed)

        steer_rad = math.radians(new_steer_deg)
        heading_rate_rad = (
            (avg_speed / self.config.wheelbase_m) * math.tan(steer_rad)
            if self.config.wheelbase_m > 0
            else 0.0
        )
        new_heading_deg = _wrap_angle_deg(
            state.heading_deg + math.degrees(heading_rate_rad) * dt
        )

        heading_rad = math.radians(new_heading_deg)
        dx = avg_speed * math.cos(heading_rad) * dt
        dy = avg_speed * math.sin(heading_rad) * dt

        new_x = state.x + dx
        new_y = state.y + dy
        step_distance = math.hypot(dx, dy)

        return VehicleState(
            x=new_x,
            y=new_y,
            heading_deg=new_heading_deg,
            speed_mps=new_speed,
            acceleration_mps2=effective_accel,
            steering_angle_deg=new_steer_deg,
            throttle=cmd.throttle,
            brake=cmd.brake,
            distance_travelled_m=state.distance_travelled_m + step_distance,
            length_m=state.length_m,
            width_m=state.width_m,
            current_action=cmd.action.value,
        )
