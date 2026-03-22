"""
Skin Lesion Analysis Pipeline — orchestrates all 3 models sequentially.

Flow: Image -> YOLO Detection -> U-Net Segmentation -> CNN Classification
                                                    -> Grad-CAM
                                                    -> Feature Extraction
"""

import cv2
import numpy as np
import torch

from config import (
    DEVICE,
    CNN_IMG_SIZE,
    UNET_IMG_SIZE,
    UNET_WEIGHTS,
    UNET_FINETUNED,
    CNN_WEIGHTS,
    CNN_FINETUNED,
    YOLO_CONF_THRESHOLD,
)
from pipeline.detector import YOLODetector
from pipeline.segmentor import UNetSegmentor
from pipeline.classifier import SkinClassifier
from utils.transforms import get_inference_transform
from utils.gradcam import generate_gradcam
from utils.features import extract_features
from utils.visualisation import resize_for_display


# Keys that should be None on failure
_NONE_KEYS = [
    "roi", "mask_overlay", "heatmap", "bounding_box", "yolo_confidence",
    "class_code", "class_label", "class_description", "class_index",
    "risk_level", "risk_colour", "confidence", "all_probs", "features",
]


class SkinLesionPipeline:
    """End-to-end skin lesion analysis: detection, segmentation, classification.

    Automatically selects fine-tuned weights if available, otherwise falls
    back to pretrained weights.
    """

    def __init__(
        self,
        conf_threshold: float = YOLO_CONF_THRESHOLD,
        use_finetuned: bool = True,
    ) -> None:
        """Initialise all three models and warm them up.

        Args:
            conf_threshold: YOLO detection confidence threshold.
            use_finetuned: If True, prefer fine-tuned weights when available.
        """
        # Prefer finetuned weights if they exist, fall back to pretrained
        unet_path = (
            UNET_FINETUNED
            if use_finetuned and UNET_FINETUNED.exists()
            else UNET_WEIGHTS
        )
        cnn_path = (
            CNN_FINETUNED
            if use_finetuned and CNN_FINETUNED.exists()
            else CNN_WEIGHTS
        )

        self.detector = YOLODetector(conf_threshold)
        self.segmentor = UNetSegmentor(unet_path)
        self.classifier = SkinClassifier(cnn_path)

        # Warm-up — eliminates first-call latency
        with torch.no_grad():
            self.segmentor.model(torch.zeros(1, 3, 256, 256).to(DEVICE))
            self.classifier.model(torch.zeros(1, 3, 224, 224).to(DEVICE))

        print(f"\nPipeline ready | Device: {DEVICE}")
        print(f"  U-Net : {unet_path}")
        print(f"  CNN   : {cnn_path}\n")

    def run(self, image_bgr: np.ndarray) -> dict:
        """Run the full analysis pipeline on a BGR image.

        Args:
            image_bgr: Input image in BGR format (as read by cv2.imread),
                       shape (H, W, 3), uint8.

        Returns:
            Dictionary with all analysis results. Check result['status']
            for 'success', 'no_lesion', 'empty_mask', or 'invalid_roi'.
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Stage 1 — Detect lesion
        det = self.detector.detect(image_rgb)

        if not det["detected"]:
            return {
                "status": "no_lesion",
                "message": "No lesion detected. Use a clear, well-lit close-up.",
                "annotated_img": det["annotated_image"],
                **{k: None for k in _NONE_KEYS},
            }

        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        roi = image_rgb[y1:y2, x1:x2]

        if roi.size == 0:
            return {
                "status": "invalid_roi",
                "message": "Detected region has zero area.",
                "annotated_img": det["annotated_image"],
                **{k: None for k in _NONE_KEYS},
            }

        # Stage 2 — Segment
        seg = self.segmentor.segment(roi)

        if not seg["success"]:
            return {
                "status": "empty_mask",
                "message": "Segmentation produced empty mask. Image may be unclear.",
                "annotated_img": det["annotated_image"],
                **{k: None for k in _NONE_KEYS},
            }

        # Stage 3 — Classify
        clf = self.classifier.classify(roi)

        # Stage 4 — Grad-CAM
        cnn_input = (
            get_inference_transform(CNN_IMG_SIZE)(roi).unsqueeze(0).to(DEVICE)
        )
        heatmap = generate_gradcam(
            self.classifier.model, cnn_input, clf["class_index"]
        )

        # Stage 5 — Feature extraction
        roi_display = resize_for_display(roi, (UNET_IMG_SIZE, UNET_IMG_SIZE))
        features = extract_features(roi_display, seg["mask_binary"])

        return {
            "status": "success",
            "message": "Analysis complete.",
            "annotated_img": det["annotated_image"],
            "roi": roi_display,
            "mask_overlay": seg["mask_overlay"],
            "heatmap": heatmap,
            "bounding_box": (x1, y1, x2, y2),
            "yolo_confidence": det["confidence"],
            "class_code": clf["class_code"],
            "class_label": clf["class_label"],
            "class_description": clf["class_description"],
            "class_index": clf["class_index"],
            "risk_level": clf["risk_level"],
            "risk_colour": clf["risk_colour"],
            "confidence": clf["confidence"],
            "all_probs": clf["all_probs"],
            "features": features,
        }
