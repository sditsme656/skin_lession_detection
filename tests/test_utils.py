"""Tests for utility functions."""

import numpy as np
import pytest

from utils.features import extract_features
from utils.visualisation import draw_bounding_box, encode_image_base64


class TestExtractFeatures:
    """Tests for lesion feature extraction."""

    def test_extract_features_full_mask(self):
        """Full mask should produce valid features with all required keys."""
        roi = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        mask = np.ones((256, 256), dtype=np.uint8)
        f = extract_features(roi, mask)

        for k in [
            "lesion_area", "circularity", "asymmetry", "perimeter",
            "bbox_aspect_ratio", "extent", "mean_r", "mean_g", "mean_b",
        ]:
            assert k in f

    def test_extract_features_empty_mask(self):
        """Empty mask should return zero values for all features."""
        f = extract_features(
            np.zeros((256, 256, 3), dtype=np.uint8),
            np.zeros((256, 256), dtype=np.uint8),
        )
        assert f["lesion_area"] == 0
        assert f["circularity"] == 0.0

    def test_circularity_clamped(self):
        """Circularity must be in [0, 1]."""
        roi = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        mask = np.ones((256, 256), dtype=np.uint8)
        f = extract_features(roi, mask)
        assert 0.0 <= f["circularity"] <= 1.0


class TestVisualisation:
    """Tests for visualisation utilities."""

    def test_draw_bounding_box_no_mutation(self):
        """draw_bounding_box must not modify the input array."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        original = img.copy()
        out = draw_bounding_box(img, 10, 10, 200, 200, 0.85)
        np.testing.assert_array_equal(img, original)  # input unchanged
        assert out.shape == img.shape

    def test_encode_base64_returns_string(self):
        """encode_image_base64 should return a non-empty base64 string."""
        b64 = encode_image_base64(np.zeros((100, 100, 3), dtype=np.uint8))
        assert isinstance(b64, str) and len(b64) > 10
