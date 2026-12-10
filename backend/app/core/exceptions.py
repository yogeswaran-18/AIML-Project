"""Domain exceptions for simulation and AI services."""

from __future__ import annotations


class PrototypeBaseError(Exception):
    """Base error with HTTP status code metadata."""

    status_code: int = 500

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        self.message = message


class SimulationConnectionError(PrototypeBaseError):
    """Raised when a requested simulator (such as CARLA) cannot be reached."""

    status_code = 503


class SimulationStateError(PrototypeBaseError):
    """Raised on invalid simulation lifecycle transitions or unsupported modes."""

    status_code = 400


class SimulationConflictError(PrototypeBaseError):
    """Raised when manual control conflicts with active autonomous DQN driving."""

    status_code = 409


class AIModelUnavailableError(PrototypeBaseError):
    """Raised when TensorFlow/existing ML modules cannot run inference."""

    status_code = 503
