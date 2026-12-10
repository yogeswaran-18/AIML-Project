"""CNN perception service integrating existing models/cnn_model.py and utils/preprocess.py."""

from __future__ import annotations

import base64
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.app.core.config import Settings, ensure_repo_root_on_path
from backend.app.services.simulation_adapter import utc_now_iso

logger = logging.getLogger(__name__)

CNN_ACTION_LABELS: Dict[int, str] = {
    0: "turn_left",
    1: "maintain_lane",
    2: "turn_right",
}


@dataclass
class PerceptionStatusInfo:
    """Current readiness of the existing CNN model and weights."""

    status: str  # "model_loaded" | "missing_weights" | "initializing" | "model_unavailable"
    model_loaded: bool
    weights_loaded: bool
    weights_path: Optional[str]
    framework: str
    architecture: str
    expected_input_shape: List[int]
    output_type: str
    supports_object_detection: bool
    supports_bounding_boxes: bool
    preprocessing: str
    error: Optional[str] = None


@dataclass
class PerceptionInferenceResult:
    """Result of a single CNN perception evaluation (never fabricated)."""

    status: str  # "inference_successful" | "inference_failed" | "model_unavailable" | "missing_weights"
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
    note: str = ""
    error: Optional[str] = None
    action_labels: Dict[int, str] = field(default_factory=lambda: dict(CNN_ACTION_LABELS))


class InvalidImageError(ValueError):
    """Raised when an input image cannot be decoded or validated for CNN preprocessing."""


class CNNPerceptionService:
    """Manages cached CNN model loading, OpenCV preprocessing, and inference."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._model: Any = None
        self._preprocess_fn: Any = None
        self._initializing: bool = False
        self._model_loaded: bool = False
        self._weights_loaded: bool = False
        self._weights_path: Optional[str] = None
        self._load_error: Optional[str] = None
        self._latest_result: Optional[PerceptionInferenceResult] = None

    def _discover_weights_path(self) -> Optional[Path]:
        if self.settings.model_weights_path:
            configured = Path(self.settings.model_weights_path)
            if configured.is_file():
                return configured
        if self.settings.checkpoints_dir.exists():
            for pattern in ("*.weights.h5", "*.h5", "*.keras"):
                matches = sorted(self.settings.checkpoints_dir.glob(pattern))
                if matches:
                    return matches[0]
        for pattern in ("*.weights.h5", "*.h5", "*.keras"):
            matches = sorted(self.settings.repo_root.glob(pattern))
            if matches:
                return matches[0]
        return None

    def start_async_init(self) -> None:
        """Warm up CNN model loading in a background thread so API startup stays fast."""
        if self._model_loaded or self._load_error is not None or self._initializing:
            return
        self._initializing = True
        worker = threading.Thread(
            target=self.load_model, name="cnn-perception-loader", daemon=True
        )
        worker.start()

    def load_model(self) -> None:
        """Load models/cnn_model.py once and attach trained weights if present on disk."""
        with self._lock:
            if self._model_loaded or self._load_error is not None:
                self._initializing = False
                return

            self._initializing = True
            ensure_repo_root_on_path()
            try:
                from models.cnn_model import build_model
                from utils.preprocess import preprocess

                model = build_model(
                    self.settings.state_shape,
                    self.settings.action_size,
                )
                self._model = model
                self._preprocess_fn = preprocess
                self._model_loaded = True

                weights_file = self._discover_weights_path()
                if weights_file is not None:
                    model.load_weights(str(weights_file))
                    self._weights_loaded = True
                    self._weights_path = str(weights_file)
                    logger.info("Loaded CNN weights from %s", weights_file)
                else:
                    self._weights_loaded = False
                    self._weights_path = None
                    logger.warning(
                        "CNN architecture built, but no trained weights exist on disk."
                    )
            except Exception as exc:
                self._model = None
                self._model_loaded = False
                self._weights_loaded = False
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.error("CNN model unavailable: %s", self._load_error)
            finally:
                self._initializing = False

    def get_status(self) -> PerceptionStatusInfo:
        """Return current CNN status without blocking while background loading runs."""
        if not self._model_loaded and self._load_error is None:
            self.start_async_init()
            return PerceptionStatusInfo(
                status="initializing",
                model_loaded=False,
                weights_loaded=False,
                weights_path=None,
                framework="tensorflow.keras",
                architecture="models.cnn_model.build_model",
                expected_input_shape=list(self.settings.state_shape),
                output_type="dqn_action_q_values",
                supports_object_detection=False,
                supports_bounding_boxes=False,
                preprocessing="utils/preprocess.py (cv2.resize 224x224 + /255.0)",
                error="Loading TensorFlow CNN model in background...",
            )

        if not self._model_loaded:
            return PerceptionStatusInfo(
                status="model_unavailable",
                model_loaded=False,
                weights_loaded=False,
                weights_path=None,
                framework="tensorflow.keras",
                architecture="models.cnn_model.build_model",
                expected_input_shape=list(self.settings.state_shape),
                output_type="dqn_action_q_values",
                supports_object_detection=False,
                supports_bounding_boxes=False,
                preprocessing="utils/preprocess.py (cv2.resize 224x224 + /255.0)",
                error=self._load_error,
            )

        if not self._weights_loaded:
            return PerceptionStatusInfo(
                status="missing_weights",
                model_loaded=True,
                weights_loaded=False,
                weights_path=None,
                framework="tensorflow.keras",
                architecture="models.cnn_model.build_model",
                expected_input_shape=list(self.settings.state_shape),
                output_type="dqn_action_q_values",
                supports_object_detection=False,
                supports_bounding_boxes=False,
                preprocessing="utils/preprocess.py (cv2.resize 224x224 + /255.0)",
                error="No trained model weights (.h5/.keras) found on disk.",
            )

        return PerceptionStatusInfo(
            status="model_loaded",
            model_loaded=True,
            weights_loaded=True,
            weights_path=self._weights_path,
            framework="tensorflow.keras",
            architecture="models.cnn_model.build_model",
            expected_input_shape=list(self.settings.state_shape),
            output_type="dqn_action_q_values",
            supports_object_detection=False,
            supports_bounding_boxes=False,
            preprocessing="utils/preprocess.py (cv2.resize 224x224 + /255.0)",
            error=None,
        )

    @staticmethod
    def decode_base64_image(image_base64: str) -> np.ndarray:
        """Decode a raw or data-URL base64 image into an RGB uint8 numpy array."""
        if not isinstance(image_base64, str) or not image_base64.strip():
            raise InvalidImageError("Invalid image input: base64 payload is empty.")

        encoded = image_base64.strip()
        if "," in encoded and encoded.lower().startswith("data:image"):
            encoded = encoded.split(",", 1)[1]

        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise InvalidImageError(f"Invalid base64 image encoding: {exc}") from exc

        if not raw_bytes:
            raise InvalidImageError("Invalid image input: decoded byte buffer is empty.")

        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise InvalidImageError(
                "Invalid image input: bytes could not be decoded as a valid image."
            )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def validate_frame_array(frame: np.ndarray) -> np.ndarray:
        """Validate an RGB/BGR image array before feeding utils/preprocess.py."""
        if frame is None:
            raise InvalidImageError("Invalid image input: frame is None.")
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] != 3:
            raise InvalidImageError(
                f"Invalid image shape {arr.shape}; expected 3-channel (H, W, 3) image."
            )
        if np.issubdtype(arr.dtype, np.floating):
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise InvalidImageError("Invalid image input: contains NaN or Inf values.")
            if float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
                return (arr * 255.0).astype(np.uint8)
            return np.clip(arr, 0, 255).astype(np.uint8)
        return np.clip(arr, 0, 255).astype(np.uint8)

    def _preprocess_image(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Run existing utils/preprocess.py without altering it."""
        ensure_repo_root_on_path()
        if self._preprocess_fn is None:
            from utils.preprocess import preprocess

            self._preprocess_fn = preprocess
        processed = self._preprocess_fn(rgb_uint8)
        arr = np.asarray(processed, dtype=np.float32)
        return np.reshape(arr, (1, *self.settings.state_shape))

    @staticmethod
    def _softmax(values: np.ndarray) -> List[float]:
        shifted = values - np.max(values)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps)
        return [round(float(p), 6) for p in probs]

    def run_inference(
        self,
        frame: np.ndarray,
        frame_source: str = "simulation_camera",
        allow_untrained: bool = False,
    ) -> PerceptionInferenceResult:
        """Validate/preprocess an image and run inference through the cached CNN model."""
        rgb_uint8 = self.validate_frame_array(frame)
        img_shape = list(rgb_uint8.shape)
        # Validate preprocessing works before model gate
        input_tensor = self._preprocess_image(rgb_uint8)

        status_info = self.get_status()
        if not status_info.model_loaded:
            result = PerceptionInferenceResult(
                status="model_unavailable",
                inference_successful=False,
                model_loaded=False,
                weights_loaded=False,
                framework=status_info.framework,
                architecture=status_info.architecture,
                output_type=status_info.output_type,
                supports_object_detection=False,
                supports_bounding_boxes=False,
                image_shape=img_shape,
                frame_source=frame_source,
                evaluated_at=utc_now_iso(),
                note="CNN model is unavailable in this environment; no inference performed.",
                error=status_info.error,
            )
            self._latest_result = result
            return result

        if not self._weights_loaded and not allow_untrained:
            result = PerceptionInferenceResult(
                status="missing_weights",
                inference_successful=False,
                model_loaded=True,
                weights_loaded=False,
                framework=status_info.framework,
                architecture=status_info.architecture,
                output_type=status_info.output_type,
                supports_object_detection=False,
                supports_bounding_boxes=False,
                image_shape=img_shape,
                frame_source=frame_source,
                evaluated_at=utc_now_iso(),
                note=(
                    "CNN architecture is loaded, but trained weights are missing; "
                    "refusing to emit untrained weights as perception predictions."
                ),
                error="Missing trained CNN weights (.h5/.keras).",
            )
            self._latest_result = result
            return result

        try:
            t0 = time.perf_counter()
            raw_tensor = self._model.predict(input_tensor, verbose=0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logits = np.asarray(raw_tensor[0], dtype=np.float64)
            raw_list = [round(float(v), 6) for v in logits]
            conf_list = self._softmax(logits)
            pred_idx = int(np.argmax(logits))
            result = PerceptionInferenceResult(
                status="inference_successful",
                inference_successful=True,
                model_loaded=True,
                weights_loaded=self._weights_loaded,
                framework=status_info.framework,
                architecture=status_info.architecture,
                output_type=status_info.output_type,
                supports_object_detection=False,
                supports_bounding_boxes=False,
                predicted_class_index=pred_idx,
                predicted_label=CNN_ACTION_LABELS.get(pred_idx, f"class_{pred_idx}"),
                raw_outputs=raw_list,
                confidence_scores=conf_list,
                inference_time_ms=round(elapsed_ms, 3),
                image_shape=img_shape,
                frame_source=frame_source,
                evaluated_at=utc_now_iso(),
                note=(
                    "Actual CNN forward pass with loaded weights (action Q-value regression; no bounding boxes)."
                    if self._weights_loaded
                    else "Diagnostic CNN forward pass with UNTRAINED weights (allow_untrained=True)."
                ),
                error=None,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.exception("CNN inference failed")
            result = PerceptionInferenceResult(
                status="inference_failed",
                inference_successful=False,
                model_loaded=True,
                weights_loaded=self._weights_loaded,
                framework=status_info.framework,
                architecture=status_info.architecture,
                output_type=status_info.output_type,
                supports_object_detection=False,
                supports_bounding_boxes=False,
                image_shape=img_shape,
                frame_source=frame_source,
                evaluated_at=utc_now_iso(),
                note="CNN forward pass failed during inference.",
                error=err,
            )

        self._latest_result = result
        return result

    def get_latest(self) -> PerceptionInferenceResult:
        """Return latest inference result or current model availability status."""
        if self._latest_result is not None:
            return self._latest_result

        status_info = self.get_status()
        return PerceptionInferenceResult(
            status=status_info.status,
            inference_successful=False,
            model_loaded=status_info.model_loaded,
            weights_loaded=status_info.weights_loaded,
            framework=status_info.framework,
            architecture=status_info.architecture,
            output_type=status_info.output_type,
            supports_object_detection=False,
            supports_bounding_boxes=False,
            evaluated_at=None,
            note="No CNN perception inference has been executed yet.",
            error=status_info.error,
        )
