"""
U-Net Segmentation Model for Skin Lesion Detection.

U-Net was introduced by Ronneberger et al. in 2015 for biomedical image
segmentation. It was originally designed for cell segmentation in microscopy
images, where labelled training data is scarce and precise localisation is
critical.

Architecture — Encoder-Decoder with Skip Connections:

The U-Net follows an encoder-decoder structure shaped like the letter "U":

  1. ENCODER (left side / contracting path):
     Each level applies two 3x3 convolutions followed by a 2x2 max-pooling
     operation. This progressively reduces spatial resolution while increasing
     the number of feature channels, capturing increasingly abstract and
     high-level features (e.g., edges → textures → shapes → object parts).

  2. BOTTLENECK (bottom of the U):
     The deepest layer captures the most compressed, semantically rich
     representation of the input image. It contains the most feature channels
     but the smallest spatial dimensions.

  3. DECODER (right side / expanding path):
     Each level applies a 2x2 transposed convolution (upsampling) to increase
     spatial resolution, then concatenates the result with the corresponding
     encoder feature map via a SKIP CONNECTION, followed by two 3x3 convolutions.

  4. SKIP CONNECTIONS (the horizontal bridges of the U):
     These directly connect encoder feature maps to decoder levels at the same
     spatial resolution. Without them, fine spatial details (like lesion edges)
     would be lost during the encoding process. Skip connections allow the
     decoder to combine high-level semantic information (from the bottleneck)
     with fine-grained spatial information (from the encoder), producing
     precise segmentation boundaries.

Output:
  A single-channel sigmoid output where each pixel value represents the
  probability (0.0 to 1.0) that the pixel belongs to a skin lesion.
  Thresholding this at 0.5 produces a binary segmentation mask.

This implementation uses a lightweight channel configuration (32-64-128-256-512)
suitable for CPU inference on laptops while maintaining good segmentation quality.
"""

import torch
import torch.nn as nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two Conv2D -> BatchNorm -> ReLU layers. Standard U-Net building block.

    Each convolution uses 3x3 kernels with padding=1 to preserve spatial
    dimensions. BatchNorm stabilises training, and ReLU introduces
    non-linearity so the network can learn complex patterns.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels.

    Returns:
        nn.Sequential containing the two conv-bn-relu blocks.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """U-Net segmentation network for skin lesion boundary detection.

    Input:  (B, 3, H, W) — batch of RGB images normalised to [0, 1].
    Output: (B, 1, H, W) — per-pixel lesion probability maps in [0, 1].

    The network uses 4 encoder levels, a bottleneck, and 4 decoder levels
    with skip connections. Channel progression: 3 -> 32 -> 64 -> 128 -> 256 -> 512.
    """

    def __init__(self) -> None:
        super().__init__()

        # Encoder — progressively extract higher-level features
        self.enc1 = conv_block(3, 32)     # input: RGB image -> 32 feature maps
        self.enc2 = conv_block(32, 64)
        self.enc3 = conv_block(64, 128)
        self.enc4 = conv_block(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck — deepest representation
        self.bottleneck = conv_block(256, 512)

        # Decoder — upsample + merge with encoder skip connections
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = conv_block(512, 256)   # 512 = 256 upsampled + 256 skip

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = conv_block(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = conv_block(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = conv_block(64, 32)

        # Output — 1x1 conv collapses to single channel, sigmoid gives probability
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the U-Net.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Segmentation mask of shape (B, 1, H, W) with values in [0, 1].
        """
        # Encode — save feature maps before pooling for skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decode — upsample then concatenate matching encoder output
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.sigmoid(self.out_conv(d1))
        # Output shape: (B, 1, H, W) — values in [0, 1]
