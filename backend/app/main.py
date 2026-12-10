"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import precheck_non_tf_modules, router as api_router
from backend.app.core.config import ensure_repo_root_on_path, get_settings
from backend.app.core.exceptions import PrototypeBaseError
from backend.app.core.logging import configure_logging
from backend.app.services.ai_service import AIService
from backend.app.services.dqn_service import DQNAutonomousService
from backend.app.services.metrics_service import MetricsService
from backend.app.services.perception_service import CNNPerceptionService
from backend.app.services.simulation_manager import SimulationManager
from backend.app.services.training_history_store import TrainingHistoryStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup and cleanly stop simulation on shutdown."""
    settings = get_settings()
    configure_logging(settings.log_level)
    ensure_repo_root_on_path()

    precheck_non_tf_modules()
    history_store = TrainingHistoryStore(settings.training_db_path)
    ai_service = AIService(settings)
    perception_service = CNNPerceptionService(settings)
    dqn_service = DQNAutonomousService(settings, history_store=history_store)
    metrics_service = MetricsService(settings, history_store=history_store)
    simulation_manager = SimulationManager(
        settings,
        ai_service,
        dqn_service=dqn_service,
        history_store=history_store,
        perception_service=perception_service,
    )

    def _init_ai_sequential() -> None:
        ai_service.initialize()
        if ai_service.is_available:
            perception_service.load_model()
            dqn_service.load_agent()
        else:
            err = ai_service.init_error or "TensorFlow runtime unavailable."
            perception_service._load_error = err
            perception_service._initializing = False
            dqn_service._load_error = err
            dqn_service._initializing = False

    ai_service._initializing = True
    perception_service._initializing = True
    dqn_service._initializing = True
    threading.Thread(
        target=_init_ai_sequential, name="ai-stack-init", daemon=True
    ).start()

    app.state.settings = settings
    app.state.history_store = history_store
    app.state.ai_service = ai_service
    app.state.perception_service = perception_service
    app.state.dqn_service = dqn_service
    app.state.metrics_service = metrics_service
    app.state.simulation_manager = simulation_manager

    logger.info("Backend initialized (repo_root=%s)", settings.repo_root)
    try:
        yield
    finally:
        dqn_service.stop_training()
        simulation_manager.stop()
        logger.info("Backend shutdown complete")


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Prototype backend wrapping the existing AIML-Project CNN perception model, "
            "DQN agent, CARLA adapter interface, and local 2D fallback simulator."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(PrototypeBaseError)
    async def prototype_error_handler(_request: Request, exc: PrototypeBaseError) -> JSONResponse:
        logger.warning("Handled domain error (%s): %s", exc.status_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_type": type(exc).__name__},
        )

    app.include_router(api_router, prefix=settings.api_prefix)
    return app


app = create_app()
