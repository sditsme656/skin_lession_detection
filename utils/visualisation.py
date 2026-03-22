"""
Visualisation utilities for skin lesion detection results.

Provides functions for drawing bounding boxes, overlaying segmentation masks,
resizing images for display, and encoding images to base64 for web rendering.

Important: All functions operate on copies of input arrays — originals are
never modified.
"""

import base64
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from config import UNET_IMG_SIZE


def draw_bounding_box(
    image_rgb: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    confidence: float,
    colour: tuple = (255, 80, 80),
    thickness: int = 3,
) -> np.ndarray:
    """Draw a labelled bounding box on a copy of the image.

    Args:
        image_rgb: RGB image, shape (H, W, 3), uint8.
        x1, y1, x2, y2: Box corner coordinates.
        confidence: Detection confidence (0.0 to 1.0).
        colour: RGB tuple for the box colour.
        thickness: Line thickness in pixels.

    Returns:
        Copy of image with bounding box and label drawn.
    """
    annotated = image_rgb.copy()
    # OpenCV uses BGR internally but we keep RGB for consistency
    cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, thickness)

    # Label above the box
    label = f"Lesion {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    label_thickness = 2
    (label_w, label_h), baseline = cv2.getTextSize(
        label, font, font_scale, label_thickness
    )

    # Background rectangle for label readability
    label_y1 = max(y1 - label_h - baseline - 6, 0)
    cv2.rectangle(
        annotated,
        (x1, label_y1),
        (x1 + label_w + 4, y1),
        colour,
        cv2.FILLED,
    )
    cv2.putText(
        annotated,
        label,
        (x1 + 2, y1 - baseline - 2),
        font,
        font_scale,
        (255, 255, 255),
        label_thickness,
    )

    return annotated


def apply_mask_overlay(
    roi_rgb: np.ndarray,
    mask_binary: np.ndarray,
    colour: tuple = (0, 220, 120),
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a coloured overlay on mask=1 pixels.

    Args:
        roi_rgb: RGB image, shape (H, W, 3), uint8.
        mask_binary: Binary mask, shape (H, W), uint8 with values {0, 1}.
        colour: RGB tuple for the overlay colour.
        alpha: Blend factor (0=transparent, 1=opaque).

    Returns:
        Overlay image resized to (UNET_IMG_SIZE, UNET_IMG_SIZE).
    """
    # Resize ROI to match mask dimensions
    display = cv2.resize(
        roi_rgb.copy(), (UNET_IMG_SIZE, UNET_IMG_SIZE), interpolation=cv2.INTER_AREA
    )

    # Resize mask if needed
    if mask_binary.shape[:2] != (UNET_IMG_SIZE, UNET_IMG_SIZE):
        mask_resized = cv2.resize(
            mask_binary, (UNET_IMG_SIZE, UNET_IMG_SIZE),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        mask_resized = mask_binary

    # Create colour overlay
    overlay = display.copy()
    mask_bool = mask_resized == 1
    overlay[mask_bool] = colour

    # Blend original and overlay
    result = display.copy()
    result[mask_bool] = cv2.addWeighted(
        display, 1 - alpha, overlay, alpha, 0
    )[mask_bool]

    return result


def resize_for_display(
    image_rgb: np.ndarray, target_size: tuple = (256, 256)
) -> np.ndarray:
    """Resize an image for display purposes.

    Args:
        image_rgb: RGB image, shape (H, W, 3), uint8.
        target_size: (width, height) tuple.

    Returns:
        Resized copy of the image.
    """
    return cv2.resize(
        image_rgb.copy(), target_size, interpolation=cv2.INTER_AREA
    )


def encode_image_base64(image_rgb: np.ndarray) -> str:
    """Convert a numpy RGB image to a base64-encoded PNG string.

    The returned string can be used directly in HTML:
        <img src="data:image/png;base64,{returned_string}">

    Args:
        image_rgb: RGB image, shape (H, W, 3), uint8.

    Returns:
        Base64-encoded PNG string.
    """
    pil_img = Image.fromarray(image_rgb)
    buffer = BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")
