"""
Lesion feature extraction using OpenCV.

Computes geometric and colour features from a segmented lesion region.
These features provide interpretable clinical metrics (area, circularity,
asymmetry, colour) that complement the CNN's classification output.
"""

import cv2
import numpy as np


def extract_features(
    roi_rgb: np.ndarray, mask_binary: np.ndarray
) -> dict:
    """Extract geometric and colour features from a lesion ROI and its mask.

    Args:
        roi_rgb: RGB image of the region of interest, shape (H, W, 3), uint8.
        mask_binary: Binary segmentation mask, shape (H, W), uint8 with values {0, 1}.

    Returns:
        Dictionary with 9 feature keys:
          lesion_area, perimeter, circularity, asymmetry,
          bbox_aspect_ratio, extent, mean_r, mean_g, mean_b.
    """
    # Handle empty mask — return zeros for all features
    lesion_area = int(mask_binary.sum())
    if lesion_area == 0:
        return {
            "lesion_area": 0,
            "perimeter": 0.0,
            "circularity": 0.0,
            "asymmetry": 0.0,
            "bbox_aspect_ratio": 0.0,
            "extent": 0.0,
            "mean_r": 0.0,
            "mean_g": 0.0,
            "mean_b": 0.0,
        }

    # Find contours on the binary mask
    # Multiply by 255 because findContours expects 0/255 range
    contours, _ = cv2.findContours(
        (mask_binary * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if len(contours) == 0:
        perimeter = 0.0
        circularity = 0.0
        bbox_aspect_ratio = 0.0
        extent = 0.0
    else:
        # Use the largest contour
        largest = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(largest, closed=True))

        # Circularity: perfect circle = 1.0
        circularity = (4.0 * np.pi * lesion_area) / (perimeter ** 2 + 1e-6)
        circularity = float(np.clip(circularity, 0.0, 1.0))

        # Bounding rectangle features
        x, y, w, h = cv2.boundingRect(largest)
        bbox_aspect_ratio = float(w / (h + 1e-6))
        extent = float(lesion_area / (w * h + 1e-6))

    # Asymmetry is the complement of circularity
    asymmetry = 1.0 - circularity

    # Colour features — mean RGB of pixels inside the mask
    pixels = roi_rgb[mask_binary == 1] / 255.0
    mean_r = float(pixels[:, 0].mean()) if len(pixels) > 0 else 0.0
    mean_g = float(pixels[:, 1].mean()) if len(pixels) > 0 else 0.0
    mean_b = float(pixels[:, 2].mean()) if len(pixels) > 0 else 0.0

    return {
        "lesion_area": lesion_area,
        "perimeter": perimeter,
        "circularity": circularity,
        "asymmetry": asymmetry,
        "bbox_aspect_ratio": bbox_aspect_ratio,
        "extent": extent,
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
    }
