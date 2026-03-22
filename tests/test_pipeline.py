"""Tests for the detection pipeline."""

import numpy as np
import pytest

from config import CLASS_NAMES
from pipeline.detector import YOLODetector
from pipeline import SkinLesionPipeline


class TestYOLODetector:
    """Tests for the YOLO detection wrapper."""

    def test_detector_no_detection(self):
        """A blank image should produce no detection."""
        detector = YOLODetector()
        result = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        assert result["detected"] is False


class TestPipeline:
    """Tests for the full analysis pipeline."""

    @pytest.fixture(scope="class")
    def pipeline_and_result(self):
        """Create pipeline once and run on a dummy image."""
        pipeline = SkinLesionPipeline()
        dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = pipeline.run(dummy)
        return pipeline, result

    def test_pipeline_result_keys(self, pipeline_and_result):
        """Pipeline result must contain all required keys."""
        _, result = pipeline_and_result
        required_keys = [
            "status", "message", "annotated_img", "roi", "mask_overlay",
            "heatmap", "bounding_box", "yolo_confidence", "class_code",
            "class_label", "class_description", "class_index",
            "risk_level", "risk_colour", "confidence", "all_probs", "features",
        ]
        for k in required_keys:
            assert k in result

    def test_pipeline_status_values(self, pipeline_and_result):
        """Pipeline status must be one of the defined values."""
        _, result = pipeline_and_result
        assert result["status"] in {"success", "no_lesion", "empty_mask", "invalid_roi"}

    def test_all_probs_keys(self, pipeline_and_result):
        """If successful, all_probs must contain all 7 class keys."""
        _, result = pipeline_and_result
        if result["status"] == "success":
            assert set(result["all_probs"].keys()) == set(CLASS_NAMES)
