"""
YOLO v8-nano detection wrapper for skin lesion localisation.

Uses the Ultralytics YOLOv8n model pretrained on COCO to detect objects
in skin images. While YOLO was trained on general objects (not skin lesions
specifically), it can still localise prominent regions in dermoscopic images.
For best results, fine-tune on a skin lesion detection dataset.
"""

import numpy as np
from ultralytics import YOLO

from config import WEIGHTS_DIR, YOLO_MODEL_NAME, YOLO_CONF_THRESHOLD
from utils.visualisation import draw_bounding_box


class YOLODetector:
    """Wrapper around YOLOv8n for lesion detection.

    Detects the most prominent object in a skin image and returns
    its bounding box coordinates and confidence score.
    """

    def __init__(self, conf_threshold: float = YOLO_CONF_THRESHOLD) -> None:
        """Initialise the YOLO detector.

        Args:
            conf_threshold: Minimum confidence threshold for detections.
        """
        weights_path = WEIGHTS_DIR / YOLO_MODEL_NAME
        if weights_path.exists():
            self.model = YOLO(str(weights_path))
        else:
            # Fallback: ultralytics will auto-download yolov8n.pt
            self.model = YOLO(YOLO_MODEL_NAME)
        self.conf_threshold = conf_threshold
        print("YOLO detector ready (YOLOv8n, COCO pretrained)")

    def detect(self, image_rgb: np.ndarray) -> dict:
        """Run YOLO detection on an RGB image.

        Args:
            image_rgb: Input image, shape (H, W, 3), uint8, RGB.

        Returns:
            Dictionary with keys:
              detected (bool), x1, y1, x2, y2 (int or None),
              confidence (float), annotated_image (np.ndarray).
        """
        results = self.model(image_rgb, verbose=False, conf=self.conf_threshold)
        boxes = results[0].boxes

        if len(boxes) == 0:
            return {
                "detected": False,
                "x1": None,
                "y1": None,
                "x2": None,
                "y2": None,
                "confidence": 0.0,
                "annotated_image": image_rgb.copy(),
            }

        # Take the box with highest confidence
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = map(int, boxes.xyxy[best_idx].tolist())
        confidence = float(boxes.conf[best_idx])

        annotated = draw_bounding_box(image_rgb, x1, y1, x2, y2, confidence)

        return {
            "detected": True,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": confidence,
            "annotated_image": annotated,
        }
