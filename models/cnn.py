"""
CNN Classifier for 7-Class Skin Lesion Diagnosis.

Transfer Learning — Plain English Explanation:
  Instead of training a neural network from scratch (which requires millions
  of images and days of compute), we start with a network that has already
  learned to recognise visual patterns from a large dataset (ImageNet, which
  contains 1.2 million natural images across 1,000 categories). The early
  layers of such a network have learned universal visual features — edges,
  textures, colours, shapes — that are useful for almost any image task.
  We keep these learned features and only replace the final classification
  layer to output our 7 skin lesion classes instead of 1,000 ImageNet classes.

Why MobileNetV3-Small:
  MobileNetV3-Small is a lightweight architecture designed by Google for
  mobile and edge devices. It uses depthwise separable convolutions and
  neural architecture search (NAS) to achieve strong accuracy with very
  few parameters (~2.5M). This makes it ideal for our use case: CPU-based
  inference on a laptop where speed matters more than squeezing out the
  last fraction of accuracy.

Two-Phase Fine-Tuning Strategy:
  Phase 1 — FREEZE backbone, train only the new classification head.
    This prevents the randomly initialised head from corrupting the
    pretrained feature extractor with large gradient updates.
  Phase 2 — UNFREEZE the top N layers of the backbone and train with a
    very small learning rate. This allows the network to adapt its
    high-level features to skin lesion patterns while preserving the
    universal low-level features learned from ImageNet.

The 7 Output Classes (HAM10000 dataset):
  0: akiec — Actinic Keratoses (precancerous)
  1: bcc   — Basal Cell Carcinoma (slow-growing cancer)
  2: bkl   — Benign Keratosis (non-cancerous)
  3: df    — Dermatofibroma (benign nodule)
  4: mel   — Melanoma (dangerous cancer)
  5: nv    — Melanocytic Nevi (common mole)
  6: vasc  — Vascular Lesion (blood vessel abnormality)
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from config import NUM_CLASSES, CNN_FINETUNE_LAYERS


class SkinCNN(nn.Module):
    """MobileNetV3-Small with a custom 7-class classification head.

    Input:  (B, 3, 224, 224) — batch of RGB images, ImageNet-normalised.
    Output: (B, num_classes)  — raw logits (apply softmax for probabilities).
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        # Load MobileNetV3-Small with ImageNet pretrained weights
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self.model = mobilenet_v3_small(weights=weights)
        print("SkinCNN: MobileNetV3-Small backbone loaded (ImageNet pretrained)")

        # Replace the classifier head for our 7 skin lesion classes
        self.model.classifier = nn.Sequential(
            nn.Linear(576, 256),
            nn.Hardswish(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),   # raw logits — softmax in inference
        )
        print(f"Head replaced: {num_classes}-class HAM10000 classifier")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through MobileNetV3-Small.

        Args:
            x: Input tensor of shape (B, 3, 224, 224).

        Returns:
            Logits tensor of shape (B, num_classes).
        """
        return self.model(x)   # shape: (B, num_classes)

    def freeze_backbone(self) -> None:
        """Freeze all feature layers. Only classifier trains."""
        for param in self.model.features.parameters():
            param.requires_grad = False

        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters()
                        if p.requires_grad)
        print(f"Backbone frozen. Trainable: {trainable:,} / {total:,} params")

    def unfreeze_top(self, n: int = CNN_FINETUNE_LAYERS) -> None:
        """Unfreeze the last n layers of the feature extractor.

        Args:
            n: Number of feature layers to unfreeze from the end.
        """
        layers = list(self.model.features.children())
        for layer in layers[-n:]:
            for param in layer.parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in self.model.parameters()
                        if p.requires_grad)
        print(f"Unfroze top {n} feature layers. Trainable: {trainable:,} params")
