"""
CNN classification wrapper for 7-class skin lesion diagnosis.

Takes a cropped ROI and classifies it into one of 7 HAM10000 diagnostic
classes, returning probabilities, risk level, and descriptive labels.
"""

from pathlib import Path

import numpy as np
import torch

from config import (
    DEVICE,
    NUM_CLASSES,
    CNN_IMG_SIZE,
    CLASS_NAMES,
    CLASS_LABELS,
    CLASS_DESCRIPTIONS,
    RISK_MAP,
    RISK_COLOURS,
)
from models.cnn import SkinCNN
from utils.transforms import get_inference_transform


class SkinClassifier:
    """Wrapper around SkinCNN for lesion classification inference."""

    def __init__(self, weights_path: Path) -> None:
        """Load CNN model with pretrained or fine-tuned weights.

        Args:
            weights_path: Path to the .pth weights file.
        """
        self.model = SkinCNN(num_classes=NUM_CLASSES).to(DEVICE)

        if weights_path.exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=DEVICE)
            )
            print(f"CNN loaded from {weights_path}")
        else:
            print(f"WARNING: CNN weights not found at {weights_path}")
            print(f"  Run: python training/finetune/finetune_cnn.py ...")

        self.model.eval()

    def classify(self, roi_rgb: np.ndarray) -> dict:
        """Classify a lesion ROI into one of 7 diagnostic classes.

        Args:
            roi_rgb: RGB image of the region of interest, shape (H, W, 3), uint8.

        Returns:
            Dictionary with classification results including class code,
            label, description, confidence, risk level, and all probabilities.
        """
        transform = get_inference_transform(CNN_IMG_SIZE)
        tensor = transform(roi_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = self.model(tensor)                          # (1, 7)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()  # (7,)

        idx = int(probs.argmax())
        class_code = CLASS_NAMES[idx]

        return {
            "class_code": class_code,
            "class_label": CLASS_LABELS[class_code],
            "class_description": CLASS_DESCRIPTIONS[class_code],
            "class_index": idx,
            "confidence": float(probs[idx]),
            "risk_level": RISK_MAP[class_code],
            "risk_colour": RISK_COLOURS[RISK_MAP[class_code]],
            "all_probs": {
                CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)
            },
        }
