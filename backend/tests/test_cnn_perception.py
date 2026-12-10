"""Unit tests for Phase 4 CNNPerceptionService, image validation, and error handling."""

from __future__ import annotations

import base64
import unittest

import numpy as np

from backend.app.core.config import get_settings
from backend.app.services.local_fallback_adapter import _encode_rgb_png_data_url
from backend.app.services.perception_service import (
    CNNPerceptionService,
    InvalidImageError,
)


class _DummyKerasModel:
    """Minimal stand-in to test caching, preprocessing, timing, and error recovery in unit tests."""

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.calls = 0

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("Simulated inference device error")
        assert batch.shape == (1, 224, 224, 3)
        assert batch.dtype == np.float32
        return np.array([[0.25, 1.5, -0.4]], dtype=np.float32)


class TestCNNPerceptionService(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = get_settings()
        self.service = CNNPerceptionService(self.settings)

    def test_real_load_model_reports_honest_status(self) -> None:
        self.service.load_model()
        status = self.service.get_status()
        # No pretrained weights exist in repo; on Windows host TF DLLs may also be blocked.
        self.assertFalse(status.weights_loaded)
        self.assertFalse(status.supports_object_detection)
        self.assertFalse(status.supports_bounding_boxes)
        self.assertIn(status.status, ("model_unavailable", "missing_weights"))

    def test_valid_and_invalid_image_decoding(self) -> None:
        sample = np.full((32, 48, 3), 120, dtype=np.uint8)
        data_url = _encode_rgb_png_data_url(sample)
        decoded = self.service.decode_base64_image(data_url)
        self.assertEqual(decoded.shape, (32, 48, 3))

        with self.assertRaises(InvalidImageError):
            self.service.decode_base64_image("")

        with self.assertRaises(InvalidImageError):
            self.service.decode_base64_image("not-valid-base64!!!")

        bad_bytes = base64.b64encode(b"not-an-image").decode("ascii")
        with self.assertRaises(InvalidImageError):
            self.service.decode_base64_image(bad_bytes)

        with self.assertRaises(InvalidImageError):
            self.service.validate_frame_array(np.zeros((224, 224, 1), dtype=np.uint8))

        bad_nan = np.zeros((224, 224, 3), dtype=np.float32)
        bad_nan[0, 0, 0] = np.nan
        with self.assertRaises(InvalidImageError):
            self.service.validate_frame_array(bad_nan)

    def test_missing_weights_blocks_untrained_perception(self) -> None:
        self.service._model = _DummyKerasModel()
        self.service._model_loaded = True
        self.service._weights_loaded = False

        frame = np.zeros((100, 140, 3), dtype=np.uint8)
        res = self.service.run_inference(frame, frame_source="unit_test", allow_untrained=False)
        self.assertEqual(res.status, "missing_weights")
        self.assertFalse(res.inference_successful)
        self.assertIsNone(res.raw_outputs)
        self.assertEqual(self.service._model.calls, 0)

    def test_cached_inference_timing_and_error_recovery(self) -> None:
        dummy = _DummyKerasModel(should_fail=True)
        self.service._model = dummy
        self.service._model_loaded = True
        self.service._weights_loaded = True
        self.service._weights_path = "simulated.h5"

        frame = np.full((120, 160, 3), 200, dtype=np.uint8)
        err_res = self.service.run_inference(frame, frame_source="unit_test")
        self.assertEqual(err_res.status, "inference_failed")
        self.assertFalse(err_res.inference_successful)
        self.assertIn("Simulated inference device error", err_res.error or "")

        # Recover cleanly on next frame without reloading model
        dummy.should_fail = False
        ok_res = self.service.run_inference(frame, frame_source="unit_test")
        self.assertEqual(ok_res.status, "inference_successful")
        self.assertTrue(ok_res.inference_successful)
        self.assertEqual(ok_res.predicted_class_index, 1)
        self.assertEqual(ok_res.predicted_label, "maintain_lane")
        self.assertIsNotNone(ok_res.inference_time_ms)
        self.assertGreaterEqual(ok_res.inference_time_ms, 0.0)
        self.assertEqual(dummy.calls, 2)


if __name__ == "__main__":
    unittest.main()
