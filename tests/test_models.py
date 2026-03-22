"""Tests for U-Net and CNN model architectures."""

import torch
import pytest

from models.unet import UNet
from models.cnn import SkinCNN


class TestUNet:
    """Tests for the U-Net segmentation model."""

    def test_unet_output_shape(self):
        """U-Net should produce (B, 1, H, W) output matching input spatial dims."""
        model = UNet()
        model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            output = model(dummy)
        assert output.shape == (1, 1, 256, 256)

    def test_unet_sigmoid_bounds(self):
        """U-Net output values must be in [0, 1] due to sigmoid activation."""
        model = UNet()
        model.eval()
        with torch.no_grad():
            dummy = torch.randn(1, 3, 256, 256)
            output = model(dummy)
        assert 0.0 <= output.min().item()
        assert output.max().item() <= 1.0


class TestSkinCNN:
    """Tests for the CNN classification model."""

    def test_cnn_output_shape(self):
        """CNN should produce (B, 7) output for 7-class classification."""
        model = SkinCNN()
        model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            output = model(dummy)
        assert output.shape == (1, 7)

    def test_cnn_freeze_backbone(self):
        """After freezing, backbone params should not require grad, classifier should."""
        model = SkinCNN()
        model.freeze_backbone()

        for p in model.model.features.parameters():
            assert not p.requires_grad

        for p in model.model.classifier.parameters():
            assert p.requires_grad

    def test_cnn_unfreeze_top(self):
        """After freezing then unfreezing top layers, some feature params should be trainable."""
        model = SkinCNN()
        model.freeze_backbone()
        model.unfreeze_top(5)

        some_trainable = any(
            p.requires_grad for p in model.model.features.parameters()
        )
        assert some_trainable
