"""
Grad-CAM visualisation for the CNN classifier.

Grad-CAM (Gradient-weighted Class Activation Mapping) shows which regions
of the input image the CNN focused on when making its classification decision.
This provides interpretability — helping users understand WHY the model
predicted a particular diagnosis, not just WHAT it predicted.
"""

import numpy as np
import torch

from config import IMAGENET_MEAN, IMAGENET_STD


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    target_layer: torch.nn.Module = None,
) -> np.ndarray:
    """Generate a Grad-CAM heatmap overlay for a given input and target class.

    Args:
        model: The CNN model (SkinCNN instance).
        input_tensor: Preprocessed input tensor, shape (1, 3, H, W).
        target_class_idx: Index of the class to generate the heatmap for.
        target_layer: The convolutional layer to hook into. If None, uses
                      the last feature layer of MobileNetV3.

    Returns:
        Heatmap overlay as (H, W, 3) uint8 numpy array (RGB).
        On failure, returns a blank image of the same spatial size.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from pytorch_grad_cam.utils.image import show_cam_on_image

        if target_layer is None:
            # MobileNetV3-Small: last feature extraction block
            target_layer = model.model.features[-1]

        cam = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(target_class_idx)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

        # Reconstruct original image for overlay by reversing normalisation
        img = input_tensor[0].cpu().clone()
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        img = img * std + mean
        img = torch.clamp(img, 0.0, 1.0)
        # Convert from (C, H, W) to (H, W, C) float32 for show_cam_on_image
        original_img = img.permute(1, 2, 0).numpy().astype(np.float32)

        overlay = show_cam_on_image(original_img, grayscale_cam, use_rgb=True)

        return overlay  # (H, W, 3) uint8

    except Exception as e:
        print(f"Grad-CAM warning: {e}")
        # Return a blank image matching the input spatial size
        h = input_tensor.shape[2] if input_tensor.dim() >= 3 else 224
        w = input_tensor.shape[3] if input_tensor.dim() >= 4 else 224
        return np.zeros((h, w, 3), dtype=np.uint8)
