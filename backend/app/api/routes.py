"""REST & SSE API endpoints for health, simulation, vehicle control, obstacles, AI, and metrics."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from functools import lru_cache
import importlib
import json
import sys
from typing import Dict, Optional

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from backend.app.core.config import ensure_repo_root_on_path, get_settings
from backend.app.schemas.api import (
    AgentActionResponse,
    AgentLifecycleResponse,
    AgentMetricsResponse,
    AgentStartRequest,
    AgentStatusResponse,
    AgentTrainRequest,
    AIDecisionResponse,
    AIHealthSummary,
    CarlaConnectRequest,
    CarlaStatusResponse,
    CarlaVehiclesResponse,
    EnvironmentObstaclesResponse,
    EpisodeDetailResponse,
    HealthResponse,
    ModuleImportStatus,
    PerceptionInferRequest,
    PerceptionResultResponse,
    PerceptionStatusResponse,
    SimulationActionResponse,
    SimulationStartRequest,
    SimulationStatusResponse,
    TrainingHistoryResponse,
    TrainingMetricsResponse,
    TrainingStatusResponse,
    VehicleControlRequest,
    VehicleControlResponse,
    VehicleTelemetryResponse,
)
from backend.app.services.carla_adapter import is_carla_sdk_installed
from backend.app.services.perception_service import InvalidImageError

router = APIRouter()

EXISTING_MODULE_NAMES = (
    "models.cnn_model",
    "agent.dqn_agent",
    "carla_env.env",
    "utils.preprocess",
)


@lru_cache(maxsize=1)
def precheck_non_tf_modules() -> Dict[str, ModuleImportStatus]:
    """Import non-TensorFlow existing modules once before background TF threads acquire import lock."""
    ensure_repo_root_on_path()
    results: Dict[str, ModuleImportStatus] = {}
    for module_name in ("carla_env.env", "utils.preprocess"):
        try:
            importlib.import_module(module_name)
            results[module_name] = ModuleImportStatus(importable=True, error=None)
        except Exception as exc:
            results[module_name] = ModuleImportStatus(
                importable=False, error=f"{type(exc).__name__}: {exc}"
            )
    return results


@lru_cache(maxsize=1)
def _check_all_existing_modules_cached() -> Dict[str, ModuleImportStatus]:
    ensure_repo_root_on_path()
    results = dict(precheck_non_tf_modules())
    for module_name in ("models.cnn_model", "agent.dqn_agent"):
        try:
            importlib.import_module(module_name)
            results[module_name] = ModuleImportStatus(importable=True, error=None)
        except Exception as exc:
            results[module_name] = ModuleImportStatus(
                importable=False, error=f"{type(exc).__name__}: {exc}"
            )
    return results


def _check_existing_modules(ai_service) -> Dict[str, ModuleImportStatus]:
    if ai_service._initialized:
        return _check_all_existing_modules_cached()

    results = dict(precheck_non_tf_modules())
    err_msg = (
        ai_service._init_error
        if ai_service._init_error is not None
        else "Initializing TensorFlow modules in background..."
    )
    for module_name in ("models.cnn_model", "agent.dqn_agent"):
        results[module_name] = ModuleImportStatus(importable=False, error=err_msg)
    return results


@router.get("/health", response_model=HealthResponse, tags=["System"])
def get_health(request: Request) -> HealthResponse:
    """Report backend service health, existing module importability, and AI readiness."""
    settings = get_settings()
    ai_service = request.app.state.ai_service
    ai_health = AIHealthSummary(**ai_service.get_health_summary())
    module_statuses = _check_existing_modules(ai_service)
    all_modules_ok = all(status.importable for status in module_statuses.values())
    overall_status = "ok" if (all_modules_ok and ai_health.available) else "degraded"

    return HealthResponse(
        status=overall_status,
        service=settings.app_name,
        version=settings.app_version,
        python_version=sys.version.split()[0],
        carla_sdk_available=is_carla_sdk_installed(),
        existing_modules=module_statuses,
        ai_status=ai_health,
    )


@router.get(
    "/simulation/status", response_model=SimulationStatusResponse, tags=["Simulation"]
)
def get_simulation_status(request: Request) -> SimulationStatusResponse:
    """Return current simulation runner status and active mode."""
    return request.app.state.simulation_manager.get_status()


@router.post(
    "/simulation/start", response_model=SimulationActionResponse, tags=["Simulation"]
)
def start_simulation(
    request: Request,
    payload: SimulationStartRequest = Body(default_factory=SimulationStartRequest),
) -> SimulationActionResponse:
    """Start the simulation loop using local_fallback, existing_car_env, or carla."""
    manager = request.app.state.simulation_manager
    status = manager.start(
        mode=payload.mode,
        use_ai_control=payload.use_ai_control,
        manual_mode=payload.manual_mode,
        carla_host=payload.carla_host,
        carla_port=payload.carla_port,
        carla_map=payload.carla_map,
        carla_vehicle_filter=payload.carla_vehicle_filter,
        carla_synchronous_mode=payload.carla_synchronous_mode,
    )
    return SimulationActionResponse(
        success=True,
        message=f"Simulation running in '{status.mode}' mode.",
        status=status,
    )


@router.post(
    "/simulation/stop", response_model=SimulationActionResponse, tags=["Simulation"]
)
def stop_simulation(request: Request) -> SimulationActionResponse:
    """Stop the active simulation loop and release resources."""
    manager = request.app.state.simulation_manager
    status = manager.stop()
    return SimulationActionResponse(
        success=True,
        message="Simulation stopped.",
        status=status,
    )


@router.post(
    "/simulation/reset", response_model=SimulationActionResponse, tags=["Simulation"]
)
def reset_simulation(request: Request) -> SimulationActionResponse:
    """Reset vehicle position and world obstacles while preserving the active mode."""
    manager = request.app.state.simulation_manager
    status = manager.reset()
    return SimulationActionResponse(
        success=True,
        message=f"Simulation reset in '{status.mode}' mode.",
        status=status,
    )


@router.post(
    "/vehicle/control", response_model=VehicleControlResponse, tags=["Vehicle"]
)
def control_vehicle(
    request: Request, payload: VehicleControlRequest
) -> VehicleControlResponse:
    """Execute a discrete vehicle control action (accelerate, brake, turn_left, turn_right, maintain_lane, stop_vehicle)."""
    manager = request.app.state.simulation_manager
    telemetry = manager.apply_vehicle_control(
        action=payload.action,
        steps=payload.steps,
        hold_manual=payload.hold_manual,
    )
    return VehicleControlResponse(
        success=True,
        action_executed=payload.action,
        steps_executed=payload.steps,
        message=f"Executed '{payload.action}' for {payload.steps} step(s).",
        telemetry=telemetry,
    )


@router.get(
    "/vehicle/telemetry", response_model=VehicleTelemetryResponse, tags=["Telemetry"]
)
def get_vehicle_telemetry(request: Request) -> VehicleTelemetryResponse:
    """Return the latest vehicle telemetry snapshot and preview frame."""
    return request.app.state.simulation_manager.get_telemetry()


@router.get(
    "/environment/obstacles",
    response_model=EnvironmentObstaclesResponse,
    tags=["Environment"],
)
def get_environment_obstacles(request: Request) -> EnvironmentObstaclesResponse:
    """Return road geometry, static obstacles, traffic vehicles, and geometric detections."""
    return request.app.state.simulation_manager.get_obstacles()


@router.get("/simulation/stream", tags=["Telemetry"])
async def stream_simulation(request: Request) -> StreamingResponse:
    """Server-Sent Events (SSE) stream pushing real-time simulation state to the React dashboard."""
    manager = request.app.state.simulation_manager

    async def event_generator():
        while True:
            if await request.is_disconnected():
                break
            packet = manager.get_realtime_packet()
            yield f"data: {json.dumps(packet)}\n\n"
            await asyncio.sleep(0.2)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/ai/decision", response_model=AIDecisionResponse, tags=["AI"])
def get_ai_decision(request: Request) -> AIDecisionResponse:
    """Return the latest real CNN+DQN inference output (never fabricated)."""
    decision = request.app.state.ai_service.get_latest_decision()
    return AIDecisionResponse(
        inference_available=decision.inference_available,
        inference_source=decision.inference_source,
        weights_loaded=decision.weights_loaded,
        model_trained=decision.model_trained,
        model_architecture=decision.model_architecture,
        action_labels=decision.action_labels,
        selected_action=decision.selected_action,
        selected_action_label=decision.selected_action_label,
        q_values=decision.q_values,
        epsilon=decision.epsilon,
        evaluated_at=decision.evaluated_at,
        note=decision.note,
        error=decision.error,
    )


@router.get(
    "/training/status", response_model=TrainingStatusResponse, tags=["Training"]
)
def get_training_status(request: Request) -> TrainingStatusResponse:
    """Return current training readiness, active session, summary counts, and checkpoint status."""
    dqn = request.app.state.dqn_service
    agent_status = _build_agent_status(request)
    return request.app.state.metrics_service.get_training_status(
        training_active=agent_status.training_active,
        agent_loaded=agent_status.agent_loaded,
        weights_loaded=agent_status.weights_loaded,
        model_trained=agent_status.model_trained,
        active_session_id=dqn.active_session_id,
        current_training_episode=dqn.current_training_episode,
        loaded_checkpoint_path=dqn.checkpoint_path,
    )


@router.get(
    "/training/metrics", response_model=TrainingMetricsResponse, tags=["Training"]
)
def get_training_metrics(request: Request) -> TrainingMetricsResponse:
    """Return aggregated and episode-wise persisted training metrics without fake values."""
    dqn = request.app.state.dqn_service
    return request.app.state.metrics_service.get_training_metrics(
        loaded_checkpoint_path=dqn.checkpoint_path
    )


@router.get(
    "/training/history", response_model=TrainingHistoryResponse, tags=["Training"]
)
def get_training_history(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    limit: Optional[int] = Query(default=None, ge=1, le=1000),
) -> TrainingHistoryResponse:
    """Return historical training sessions, episode records, and checkpoint metadata."""
    dqn = request.app.state.dqn_service
    return request.app.state.metrics_service.get_training_history(
        session_id=session_id,
        limit=limit,
        loaded_checkpoint_path=dqn.checkpoint_path,
    )


@router.get(
    "/training/episodes/{episode_id}",
    response_model=EpisodeDetailResponse,
    tags=["Training"],
)
def get_training_episode_detail(
    request: Request,
    episode_id: int,
) -> EpisodeDetailResponse:
    """Return stored metrics and linked checkpoint info for a specific persisted episode_id."""
    dqn = request.app.state.dqn_service
    detail = request.app.state.metrics_service.get_episode_detail(
        episode_id=episode_id,
        loaded_checkpoint_path=dqn.checkpoint_path,
    )
    if detail is None:
        raise HTTPException(
            status_code=404,
            detail=f"Episode record with episode_id={episode_id} was not found.",
        )
    return detail


@router.get(
    "/perception/status", response_model=PerceptionStatusResponse, tags=["Perception"]
)
def get_perception_status(request: Request) -> PerceptionStatusResponse:
    """Return CNN perception model loading status, weights availability, and capability metadata."""
    info = request.app.state.perception_service.get_status()
    return PerceptionStatusResponse(**asdict(info))


@router.post(
    "/perception/infer", response_model=PerceptionResultResponse, tags=["Perception"]
)
def run_perception_inference(
    request: Request,
    payload: PerceptionInferRequest = Body(default_factory=PerceptionInferRequest),
) -> PerceptionResultResponse:
    """Run existing CNN perception on a supplied base64 frame or latest simulation camera frame."""
    perception = request.app.state.perception_service
    manager = request.app.state.simulation_manager

    if payload.image_base64 is not None:
        try:
            frame = perception.decode_base64_image(payload.image_base64)
            frame_source = "uploaded_base64"
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif payload.use_latest_simulation_frame:
        frame, frame_source = manager.get_latest_camera_frame()
        if frame is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No simulation camera frame is available yet. "
                    "Start or step the simulation first, or supply image_base64."
                ),
            )
    else:
        raise HTTPException(
            status_code=400,
            detail="Either image_base64 must be provided or use_latest_simulation_frame must be true.",
        )

    try:
        result = perception.run_inference(
            frame=frame,
            frame_source=frame_source,
            allow_untrained=payload.allow_untrained,
        )
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PerceptionResultResponse(**asdict(result))


@router.get(
    "/perception/latest", response_model=PerceptionResultResponse, tags=["Perception"]
)
def get_latest_perception(request: Request) -> PerceptionResultResponse:
    """Return the latest CNN perception inference output or readiness state."""
    result = request.app.state.perception_service.get_latest()
    return PerceptionResultResponse(**asdict(result))


def _build_agent_status(request: Request) -> AgentStatusResponse:
    manager = request.app.state.simulation_manager
    dqn = request.app.state.dqn_service
    sim_status = manager.get_status()
    tel = manager.get_telemetry()
    info = dqn.get_status(
        autonomous_active=sim_status.autonomous_active,
        control_mode=sim_status.control_mode,
        episode=sim_status.episode,
        step=sim_status.step_count,
        current_reward=tel.reward if tel.available else None,
    )
    return AgentStatusResponse(**asdict(info))


@router.get("/agent/status", response_model=AgentStatusResponse, tags=["DQN Agent"])
def get_agent_status(request: Request) -> AgentStatusResponse:
    """Return DQN agent readiness, training/checkpoint state, and autonomous mode status."""
    return _build_agent_status(request)


@router.post("/agent/start", response_model=AgentLifecycleResponse, tags=["DQN Agent"])
def start_autonomous_agent(
    request: Request,
    payload: AgentStartRequest = Body(default_factory=AgentStartRequest),
) -> AgentLifecycleResponse:
    """Start autonomous DQN driving mode (requires loaded DQN and checkpoint unless allow_untrained=True)."""
    manager = request.app.state.simulation_manager
    sim_status = manager.start_autonomous(
        mode=payload.mode,
        allow_untrained=payload.allow_untrained,
        carla_host=payload.carla_host,
        carla_port=payload.carla_port,
        carla_map=payload.carla_map,
        carla_vehicle_filter=payload.carla_vehicle_filter,
    )
    return AgentLifecycleResponse(
        success=True,
        message=f"Autonomous DQN driving started in '{sim_status.mode}' mode.",
        agent_status=_build_agent_status(request),
        simulation_status=sim_status,
    )


@router.post("/agent/stop", response_model=AgentLifecycleResponse, tags=["DQN Agent"])
def stop_autonomous_agent(request: Request) -> AgentLifecycleResponse:
    """Immediately stop autonomous DQN driving and issue STOP_VEHICLE safety halt."""
    manager = request.app.state.simulation_manager
    sim_status = manager.stop_autonomous()
    return AgentLifecycleResponse(
        success=True,
        message="Autonomous DQN driving stopped safely; vehicle halted.",
        agent_status=_build_agent_status(request),
        simulation_status=sim_status,
    )


@router.get("/agent/action", response_model=AgentActionResponse, tags=["DQN Agent"])
def get_agent_action(request: Request) -> AgentActionResponse:
    """Return the latest DQN selected action, mapped vehicle command, and real Q-values."""
    decision = request.app.state.dqn_service.get_latest_action()
    return AgentActionResponse(**asdict(decision))


@router.get("/agent/metrics", response_model=AgentMetricsResponse, tags=["DQN Agent"])
def get_agent_metrics(request: Request) -> AgentMetricsResponse:
    """Return real live/persisted DQN training metrics (never fabricated)."""
    persisted = request.app.state.metrics_service.get_training_metrics()
    persisted_list = [ep.model_dump() for ep in persisted.episodes]
    metrics = request.app.state.dqn_service.get_metrics(persisted_list)
    return AgentMetricsResponse(**metrics)


@router.post("/agent/train", response_model=AgentMetricsResponse, tags=["DQN Agent"])
def train_dqn_agent(
    request: Request,
    payload: AgentTrainRequest = Body(default_factory=AgentTrainRequest),
) -> AgentMetricsResponse:
    """Run real DQN RL training episodes against the local simulation environment."""
    dqn = request.app.state.dqn_service
    if not dqn.is_available:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot train DQN agent: {dqn.init_error or 'DQN agent unavailable.'}",
        )
    try:
        dqn.train_on_local_env(
            episodes=payload.episodes,
            max_steps=payload.max_steps,
            batch_size=payload.batch_size,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DQN training failed: {exc}") from exc

    persisted = request.app.state.metrics_service.get_training_metrics()
    persisted_list = [ep.model_dump() for ep in persisted.episodes]
    return AgentMetricsResponse(**dqn.get_metrics(persisted_list))


@router.get("/carla/status", response_model=CarlaStatusResponse, tags=["CARLA"])
def get_carla_status(request: Request) -> CarlaStatusResponse:
    """Return real CARLA SDK, server connection, map, actor, and sensor statuses."""
    return CarlaStatusResponse(**request.app.state.simulation_manager.get_carla_status())


@router.post("/carla/connect", response_model=SimulationActionResponse, tags=["CARLA"])
def connect_carla(
    request: Request,
    payload: CarlaConnectRequest = Body(default_factory=CarlaConnectRequest),
) -> SimulationActionResponse:
    """Connect to the configured CARLA simulator server, load map, and spawn ego/sensors."""
    manager = request.app.state.simulation_manager
    status = manager.start(
        mode="carla",
        use_ai_control=payload.use_ai_control,
        manual_mode=payload.manual_mode,
        carla_host=payload.host,
        carla_port=payload.port,
        carla_map=payload.map_name,
        carla_vehicle_filter=payload.vehicle_filter,
        carla_synchronous_mode=payload.synchronous_mode,
    )
    return SimulationActionResponse(
        success=True,
        message="Connected to real CARLA simulator server.",
        status=status,
    )


@router.post("/carla/disconnect", response_model=SimulationActionResponse, tags=["CARLA"])
def disconnect_carla(request: Request) -> SimulationActionResponse:
    """Disconnect CARLA simulator cleanly and destroy spawned ego vehicle & sensors."""
    manager = request.app.state.simulation_manager
    status = manager.stop()
    return SimulationActionResponse(
        success=True,
        message="CARLA disconnected and actors cleaned up.",
        status=status,
    )


@router.get("/carla/vehicles", response_model=CarlaVehiclesResponse, tags=["CARLA"])
def get_carla_vehicles(request: Request) -> CarlaVehiclesResponse:
    """List live CARLA spawned vehicles and blueprints (requires active CARLA connection)."""
    data = request.app.state.simulation_manager.get_carla_vehicles()
    return CarlaVehiclesResponse(**data)


@router.get(
    "/carla/telemetry", response_model=VehicleTelemetryResponse, tags=["CARLA"]
)
def get_carla_telemetry(request: Request) -> VehicleTelemetryResponse:
    """Return actual CARLA vehicle telemetry and camera feed (never local fallback data)."""
    return request.app.state.simulation_manager.get_carla_telemetry()


@router.post("/carla/reset", response_model=SimulationActionResponse, tags=["CARLA"])
def reset_carla(request: Request) -> SimulationActionResponse:
    """Reset ego vehicle and sensors inside the connected CARLA world."""
    status = request.app.state.simulation_manager.reset_carla()
    return SimulationActionResponse(
        success=True,
        message="CARLA episode and actors reset.",
        status=status,
    )
