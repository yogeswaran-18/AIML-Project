"""Pydantic request and response schemas for the backend API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


SimulationMode = Literal["local_fallback", "existing_car_env", "carla"]
VehicleControlAction = Literal[
    "accelerate",
    "brake",
    "turn_left",
    "turn_right",
    "maintain_lane",
    "stop_vehicle",
]


class ModuleImportStatus(BaseModel):
    """Importability status for an existing repository Python module."""

    importable: bool
    error: Optional[str] = None


class AIHealthSummary(BaseModel):
    """Summary of AI model readiness reported by the health endpoint."""

    available: bool
    inference_source: str
    weights_loaded: bool
    model_trained: bool
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Response schema for GET /api/health."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    python_version: str
    carla_sdk_available: bool
    existing_modules: Dict[str, ModuleImportStatus]
    ai_status: AIHealthSummary


class SimulationStartRequest(BaseModel):
    """Request schema for POST /api/simulation/start."""

    mode: SimulationMode = Field(
        default="local_fallback",
        description=(
            "Simulation backend: 'local_fallback' (Phase 2 2D simulation engine), "
            "'existing_car_env' (wraps original carla_env/env.py stub), "
            "or 'carla' (live CARLA simulator server)."
        ),
    )
    use_ai_control: bool = Field(
        default=True,
        description=(
            "If true and AI inference is available, actions come from DQNAgent/CNN; "
            "otherwise uses explicit fallback rule control."
        ),
    )
    manual_mode: bool = Field(
        default=False,
        description="If true, background ticks hold the latest manual /api/vehicle/control action.",
    )
    carla_host: Optional[str] = Field(
        default=None,
        description="Optional CARLA server host override when mode='carla'.",
    )
    carla_port: Optional[int] = Field(
        default=None,
        ge=1,
        le=65535,
        description="Optional CARLA server port override when mode='carla'.",
    )
    carla_map: Optional[str] = Field(
        default=None,
        description="Optional CARLA map name override (e.g. 'Town01').",
    )
    carla_vehicle_filter: Optional[str] = Field(
        default=None,
        description="Optional CARLA vehicle blueprint filter (e.g. 'vehicle.tesla.model3').",
    )
    carla_synchronous_mode: Optional[bool] = Field(
        default=None,
        description="Optional CARLA synchronous mode override.",
    )


class SimulationStatusResponse(BaseModel):
    """Response schema for GET /api/simulation/status."""

    running: bool
    mode: SimulationMode
    mode_description: str
    connected: bool
    carla_sdk_available: bool
    step_count: int
    episode: int
    use_ai_control: bool
    manual_mode: bool = False
    autonomous_active: bool = False
    control_mode: str = "idle"
    active_control_source: str
    collision: bool = False
    destination_reached: bool = False
    available_actions: List[str] = Field(default_factory=list)
    last_error: Optional[str] = None
    started_at: Optional[str] = None


class SimulationActionResponse(BaseModel):
    """Response schema for POST /api/simulation/start, stop, and reset."""

    success: bool
    message: str
    status: SimulationStatusResponse


class VehicleControlRequest(BaseModel):
    """Request schema for POST /api/vehicle/control."""

    action: VehicleControlAction = Field(
        description="Driving control command to execute on the vehicle."
    )
    steps: int = Field(
        default=1,
        ge=1,
        le=50,
        description="Number of simulation time steps to advance with this action.",
    )
    hold_manual: bool = Field(
        default=False,
        description="If true, locks simulation into manual_mode holding this action on subsequent ticks.",
    )


class VehicleTelemetryResponse(BaseModel):
    """Response schema for GET /api/vehicle/telemetry."""

    available: bool
    mode: SimulationMode
    episode: int
    step: int
    timestamp: Optional[str] = None
    speed_mps: Optional[float] = None
    speed_kmh: Optional[float] = None
    acceleration_mps2: Optional[float] = None
    steering_angle_deg: Optional[float] = None
    steer: Optional[float] = None
    throttle: Optional[float] = None
    brake: Optional[float] = None
    lane_offset_m: Optional[float] = None
    heading_deg: Optional[float] = None
    x: Optional[float] = None
    y: Optional[float] = None
    distance_travelled_m: Optional[float] = None
    destination_distance_m: Optional[float] = None
    destination_reached: bool = False
    nearest_obstacle_distance_m: Optional[float] = None
    obstacles_in_front_count: int = 0
    collision: bool = False
    collision_type: str = "none"
    lane_invasion: bool = False
    road_boundary_violation: bool = False
    reward: Optional[float] = None
    cumulative_reward: Optional[float] = None
    done: bool = False
    current_action: Optional[str] = None
    dt_sec: Optional[float] = None
    control_source: str = "none"
    frame_preview_data_url: Optional[str] = None
    note: Optional[str] = None


class VehicleControlResponse(BaseModel):
    """Response schema for POST /api/vehicle/control."""

    success: bool
    action_executed: VehicleControlAction
    steps_executed: int
    message: str
    telemetry: VehicleTelemetryResponse


class DetectedObstacleSchema(BaseModel):
    """Geometric obstacle detection reading in front of the ego vehicle."""

    id: str
    kind: str
    label: str
    x: float
    y: float
    distance_m: float
    longitudinal_distance_m: float
    lateral_offset_m: float
    in_ego_corridor: bool


class EnvironmentObstaclesResponse(BaseModel):
    """Response schema for GET /api/environment/obstacles."""

    mode: SimulationMode
    available: bool
    detection_source: str
    road: Optional[Dict[str, Any]] = None
    ego_vehicle: Optional[Dict[str, Any]] = None
    static_obstacles: List[Dict[str, Any]] = Field(default_factory=list)
    traffic_vehicles: List[Dict[str, Any]] = Field(default_factory=list)
    detected_obstacles: List[DetectedObstacleSchema] = Field(default_factory=list)
    nearest_obstacle_distance_m: Optional[float] = None
    obstacles_in_front_count: int = 0
    collision: bool = False
    collision_type: str = "none"
    collided_obstacle_id: Optional[str] = None
    lane_invasion: bool = False
    road_boundary_violation: bool = False
    destination_reached: bool = False


class AIDecisionResponse(BaseModel):
    """Response schema for GET /api/ai/decision."""

    inference_available: bool
    inference_source: str
    weights_loaded: bool
    model_trained: bool
    model_architecture: str
    action_labels: Dict[int, str]
    selected_action: Optional[int] = None
    selected_action_label: Optional[str] = None
    q_values: Optional[List[float]] = None
    epsilon: Optional[float] = None
    evaluated_at: Optional[str] = None
    note: str
    error: Optional[str] = None


class TrainingEpisodeMetric(BaseModel):
    """Single episode metric entry parsed from persistent history or logs."""

    episode_id: Optional[int] = None
    episode: int
    session_id: Optional[str] = None
    session_episode_index: Optional[int] = None
    source: str = "dqn_training"
    reward: float
    total_reward: Optional[float] = None
    average_reward: Optional[float] = None
    running_average_reward: Optional[float] = None
    duration_sec: Optional[float] = None
    steps: Optional[int] = None
    collisions: int = 0
    outcome: Optional[str] = None
    average_speed_mps: Optional[float] = None
    average_speed_kmh: Optional[float] = None
    distance_travelled_m: Optional[float] = None
    epsilon: Optional[float] = None
    loss: Optional[float] = None
    training_time_sec: Optional[float] = None
    inference_time_ms: Optional[float] = None
    checkpoint_name: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class CheckpointInfo(BaseModel):
    """Metadata describing a persisted model checkpoint."""

    checkpoint_id: Optional[int] = None
    checkpoint_name: str
    file_path: str
    checkpoint_role: str
    session_id: Optional[str] = None
    episode_id: Optional[int] = None
    episode: Optional[int] = None
    episode_reward: Optional[float] = None
    is_best: bool = False
    backed_up_from: Optional[str] = None
    saved_at: Optional[str] = None
    exists_on_disk: bool = False
    loaded_in_agent: bool = False


class TrainingSessionSummary(BaseModel):
    """Summary of a recorded training or simulation evaluation session."""

    session_id: str
    source: str
    mode: str
    started_at: str
    ended_at: Optional[str] = None
    status: str
    target_episodes: Optional[int] = None
    episode_count: int = 0
    total_collisions: int = 0
    avg_reward: Optional[float] = None


class TrainingStatusResponse(BaseModel):
    """Response schema for GET /api/training/status."""

    training_active: bool
    agent_loaded: bool
    weights_loaded: bool
    model_trained: bool
    active_session_id: Optional[str] = None
    current_episode: Optional[int] = None
    total_episodes: int = 0
    successful_episodes: int = 0
    failed_episodes: int = 0
    total_collisions: int = 0
    average_reward: Optional[float] = None
    best_reward: Optional[float] = None
    best_checkpoint: Optional[CheckpointInfo] = None
    latest_checkpoint: Optional[CheckpointInfo] = None
    database_path: str
    message: str


class TrainingMetricsResponse(BaseModel):
    """Response schema for GET /api/training/metrics."""

    metrics_available: bool
    source: str
    weights_available: bool
    message: str
    total_episodes: int
    current_episode: Optional[int] = None
    average_reward: Optional[float] = None
    best_reward: Optional[float] = None
    successful_episodes: int = 0
    failed_episodes: int = 0
    collision_episodes: int = 0
    total_collisions: int = 0
    average_speed_mps: Optional[float] = None
    average_speed_kmh: Optional[float] = None
    average_distance_m: Optional[float] = None
    average_duration_sec: Optional[float] = None
    average_training_time_sec: Optional[float] = None
    average_inference_time_ms: Optional[float] = None
    episodes: List[TrainingEpisodeMetric]
    checkpoints: List[CheckpointInfo] = Field(default_factory=list)


class TrainingHistoryResponse(BaseModel):
    """Response schema for GET /api/training/history."""

    history_available: bool
    total_sessions: int
    total_episodes: int
    sessions: List[TrainingSessionSummary]
    episodes: List[TrainingEpisodeMetric]
    checkpoints: List[CheckpointInfo]
    message: str


class EpisodeDetailResponse(BaseModel):
    """Response schema for GET /api/training/episodes/{episode_id}."""

    episode: TrainingEpisodeMetric
    checkpoint: Optional[CheckpointInfo] = None


class CarlaConnectRequest(BaseModel):
    """Request schema for POST /api/carla/connect."""

    host: Optional[str] = None
    port: Optional[int] = Field(default=None, ge=1, le=65535)
    map_name: Optional[str] = None
    vehicle_filter: Optional[str] = None
    synchronous_mode: Optional[bool] = None
    use_ai_control: bool = True
    manual_mode: bool = False


class CarlaStatusResponse(BaseModel):
    """Response schema for GET /api/carla/status."""

    active_simulation_mode: SimulationMode
    carla_sdk_installed: bool
    connected: bool
    host: str
    port: int
    server_version: Optional[str] = None
    map_name: Optional[str] = None
    requested_map: Optional[str] = None
    available_maps: List[str] = Field(default_factory=list)
    synchronous_mode: bool = True
    fixed_delta_seconds: float = 0.05
    ego_vehicle_id: Optional[int] = None
    ego_blueprint: Optional[str] = None
    sensors: Dict[str, bool] = Field(default_factory=dict)
    collision_events: List[Dict[str, Any]] = Field(default_factory=list)
    lane_invasion_events: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


class CarlaVehiclesResponse(BaseModel):
    """Response schema for GET /api/carla/vehicles."""

    connected: bool
    ego_vehicle_id: Optional[int] = None
    spawned_vehicles: List[Dict[str, Any]] = Field(default_factory=list)
    available_blueprints: List[str] = Field(default_factory=list)


class PerceptionStatusResponse(BaseModel):
    """Response schema for GET /api/perception/status."""

    status: str
    model_loaded: bool
    weights_loaded: bool
    weights_path: Optional[str] = None
    framework: str
    architecture: str
    expected_input_shape: List[int]
    output_type: str
    supports_object_detection: bool
    supports_bounding_boxes: bool
    preprocessing: str
    error: Optional[str] = None


class PerceptionInferRequest(BaseModel):
    """Request schema for POST /api/perception/infer."""

    use_latest_simulation_frame: bool = Field(
        default=True,
        description="If true and image_base64 is omitted, runs on the latest simulation frame.",
    )
    image_base64: Optional[str] = Field(
        default=None,
        description="Optional base64-encoded PNG/JPEG camera frame (or data URL).",
    )
    allow_untrained: bool = Field(
        default=False,
        description="Diagnostic flag to permit forward pass even when trained weights are absent.",
    )


class PerceptionResultResponse(BaseModel):
    """Response schema for POST /api/perception/infer and GET /api/perception/latest."""

    status: str
    inference_successful: bool
    model_loaded: bool
    weights_loaded: bool
    framework: str
    architecture: str
    output_type: str
    supports_object_detection: bool
    supports_bounding_boxes: bool
    predicted_class_index: Optional[int] = None
    predicted_label: Optional[str] = None
    raw_outputs: Optional[List[float]] = None
    confidence_scores: Optional[List[float]] = None
    inference_time_ms: Optional[float] = None
    image_shape: Optional[List[int]] = None
    frame_source: Optional[str] = None
    evaluated_at: Optional[str] = None
    note: str
    error: Optional[str] = None
    action_labels: Dict[int, str] = Field(default_factory=dict)


class AgentStartRequest(BaseModel):
    """Request schema for POST /api/agent/start."""

    mode: SimulationMode = Field(default="local_fallback")
    allow_untrained: bool = Field(
        default=False,
        description="Explicitly allow autonomous DQN control even when no trained checkpoint is loaded.",
    )
    carla_host: Optional[str] = None
    carla_port: Optional[int] = Field(default=None, ge=1, le=65535)
    carla_map: Optional[str] = None
    carla_vehicle_filter: Optional[str] = None


class AgentTrainRequest(BaseModel):
    """Request schema for POST /api/agent/train."""

    episodes: int = Field(default=3, ge=1, le=50)
    max_steps: int = Field(default=40, ge=5, le=200)
    batch_size: int = Field(default=16, ge=4, le=64)


class AgentStatusResponse(BaseModel):
    """Response schema for GET /api/agent/status."""

    agent_loaded: bool
    weights_loaded: bool
    model_trained: bool
    training_status: str
    training_active: bool
    autonomous_active: bool
    control_mode: str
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


class AgentLifecycleResponse(BaseModel):
    """Response schema for POST /api/agent/start and POST /api/agent/stop."""

    success: bool
    message: str
    agent_status: AgentStatusResponse
    simulation_status: SimulationStatusResponse


class AgentActionResponse(BaseModel):
    """Response schema for GET /api/agent/action."""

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
    note: str
    error: Optional[str] = None


class AgentMetricsResponse(BaseModel):
    """Response schema for GET /api/agent/metrics."""

    metrics_available: bool
    weights_loaded: bool
    model_trained: bool
    training_active: bool
    epsilon: Optional[float] = None
    memory_size: int = 0
    checkpoint_path: Optional[str] = None
    total_episodes: int
    episodes: List[TrainingEpisodeMetric]
    message: str
