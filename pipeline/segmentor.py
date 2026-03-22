"""
U-Net segmentation wrapper for skin lesion boundary detection.

Takes a cropped ROI (region of interest) from the YOLO detector and
produces a binary segmentation mask indicating which pixels belong to
the lesion.
"""

from pathlib import Path

import numpy as np
import torch

from config import DEVICE, UNET_IMG_SIZE, UNET_MASK_THRESHOLD
from models.unet import UNet
from utils.transforms import get_inference_transform
from utils.visualisation import apply_mask_overlay, resize_for_display


class UNetSegmentor:
    """Wrapper around the U-Net model for lesion segmentation inference."""

    def __init__(self, weights_path: Path) -> None:
        """Load U-Net model with pretrained or fine-tuned weights.

        Args:
            weights_path: Path to the .pth weights file.
        """
        self.model = UNet().to(DEVICE)

        if weights_path.exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=DEVICE)
            )
            print(f"U-Net loaded from {weights_path}")
        else:
            print(f"WARNING: U-Net weights not found at {weights_path}")
            print(f"  Run: python training/finetune/finetune_unet.py ...")

        self.model.eval()
        self._weights_path = weights_path

    def segment(self, roi_rgb: np.ndarray) -> dict:
        """Segment a lesion ROI into a binary mask.

        Args:
            roi_rgb: RGB image of the region of interest, shape (H, W, 3), uint8.

        Returns:
            Dictionary with keys:
              success (bool), mask_binary (np.ndarray H,W uint8),
              mask_overlay (np.ndarray H,W,3 uint8), raw_pred (np.ndarray H,W float32).
        """
        transform = get_inference_transform(UNET_IMG_SIZE)
        tensor = transform(roi_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            raw = self.model(tensor)[0, 0].cpu().numpy()  # (H, W) float32

        mask_binary = (raw > UNET_MASK_THRESHOLD).astype(np.uint8)
        success = mask_binary.sum() > 0

        overlay = apply_mask_overlay(
            resize_for_display(roi_rgb, (UNET_IMG_SIZE, UNET_IMG_SIZE)),
            mask_binary,
        )

        return {
            "success": success,
            "mask_binary": mask_binary,
            "mask_overlay": overlay,
            "raw_pred": raw,
        }

    @property
    def weights_label(self) -> str:
        """Return the path of the loaded weights as a string."""
        return str(self._weights_path)
