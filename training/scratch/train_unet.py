"""
Train U-Net segmentation model from scratch on skin lesion data.

Usage:
    python training/scratch/train_unet.py \
        --img_dir data/images --mask_dir data/masks \
        [--epochs 30] [--batch 8] [--lr 1e-4]

Saves best weights to models/weights/unet_pretrained.pth based on
validation Dice coefficient. Includes early stopping.
"""

import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import (
    DEVICE,
    UNET_EPOCHS,
    UNET_BATCH,
    UNET_LR,
    UNET_WEIGHTS,
    UNET_MASK_THRESHOLD,
)
from models.unet import UNet
from utils.dataset import load_metadata, split_dataset, HAM10000Dataset
from utils.transforms import get_unet_train_transform, get_unet_val_transform


def dice_loss(
    pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6
) -> torch.Tensor:
    """Dice loss for binary segmentation.

    Dice measures overlap between prediction and ground truth.
    Loss = 1 - Dice, so minimising loss maximises overlap.

    Args:
        pred: Predicted probabilities, shape (B, 1, H, W).
        target: Ground truth masks, shape (B, 1, H, W).
        smooth: Smoothing factor to avoid division by zero.

    Returns:
        Scalar loss tensor.
    """
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (
        pred_flat.sum() + target_flat.sum() + smooth
    )
    return 1.0 - dice


def dice_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = UNET_MASK_THRESHOLD,
) -> float:
    """Compute Dice coefficient (F1 for segmentation).

    Args:
        pred: Predicted probabilities, shape (B, 1, H, W).
        target: Ground truth masks, shape (B, 1, H, W).
        threshold: Binarisation threshold for predictions.

    Returns:
        Dice coefficient as a float in [0, 1].
    """
    pred_bin = (pred > threshold).float()
    target_flat = target.contiguous().view(-1)
    pred_flat = pred_bin.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum().item()
    total = pred_flat.sum().item() + target_flat.sum().item()
    if total == 0:
        return 1.0  # both empty — perfect match
    return (2.0 * intersection) / (total + 1e-6)


def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = UNET_MASK_THRESHOLD,
) -> float:
    """Compute Intersection over Union (IoU / Jaccard Index).

    Args:
        pred: Predicted probabilities.
        target: Ground truth masks.
        threshold: Binarisation threshold.

    Returns:
        IoU score as a float.
    """
    pred_bin = (pred > threshold).float()
    pred_flat = pred_bin.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum().item()
    union = pred_flat.sum().item() + target_flat.sum().item() - intersection
    if union == 0:
        return 1.0
    return intersection / (union + 1e-6)


def main() -> None:
    """Main training loop for U-Net from scratch."""
    parser = argparse.ArgumentParser(description="Train U-Net from scratch")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to mask directory")
    parser.add_argument("--epochs", type=int, default=UNET_EPOCHS, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=UNET_BATCH, help="Batch size")
    parser.add_argument("--lr", type=float, default=UNET_LR, help="Learning rate")
    args = parser.parse_args()

    print("=" * 60)
    print("  Training U-Net FROM SCRATCH")
    print("=" * 60)
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch}")
    print(f"  LR         : {args.lr}")
    print(f"  Images     : {args.img_dir}")
    print(f"  Masks      : {args.mask_dir}")
    print("=" * 60)

    # Load metadata — for segmentation we need image_id list
    # Build a simple DataFrame from available mask files
    import pandas as pd

    mask_dir = Path(args.mask_dir)
    img_dir = Path(args.img_dir)

    # Find all images that have corresponding masks
    image_ids = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        image_id = img_path.stem
        # Check for mask existence with common naming patterns
        mask_candidates = [
            mask_dir / f"{image_id}_segmentation.png",
            mask_dir / f"{image_id}.png",
            mask_dir / f"{image_id}_mask.png",
        ]
        if any(m.exists() for m in mask_candidates):
            image_ids.append(image_id)

    if len(image_ids) == 0:
        print("ERROR: No images with matching masks found.")
        print(f"  Checked: {img_dir} for .jpg files")
        print(f"  Checked: {mask_dir} for _segmentation.png / .png files")
        sys.exit(1)

    print(f"\nFound {len(image_ids)} images with masks")

    # Create a minimal DataFrame for the dataset
    df = pd.DataFrame({"image_id": image_ids, "dx": ["nv"] * len(image_ids)})

    # Split dataset
    train_df, val_df, test_df = split_dataset(df)

    # Create datasets
    train_ds = HAM10000Dataset(
        train_df, args.img_dir, args.mask_dir,
        transform=get_unet_train_transform(),
        mode="segmentation",
    )
    val_ds = HAM10000Dataset(
        val_df, args.img_dir, args.mask_dir,
        transform=get_unet_val_transform(),
        mode="segmentation",
    )
    test_ds = HAM10000Dataset(
        test_df, args.img_dir, args.mask_dir,
        transform=get_unet_val_transform(),
        mode="segmentation",
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    # Model, loss, optimizer
    model = UNet().to(DEVICE)
    bce_loss = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_dice = 0.0
    patience_counter = 0
    early_stop_patience = 7

    print(f"\n{'─' * 60}")
    print("  Training started")
    print(f"{'─' * 60}\n")

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            pred = model(images)
            loss = dice_loss(pred, masks) + bce_loss(pred, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                pred = model(images)
                loss = dice_loss(pred, masks) + bce_loss(pred, masks)
                val_loss += loss.item()
                val_dice += dice_coefficient(pred, masks)

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)

        scheduler.step(val_dice)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Val Dice {val_dice:.4f}"
        )

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), UNET_WEIGHTS)
            print(f"  → Best model saved (Dice: {best_dice:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {early_stop_patience} epochs)")
                break

    # ── Evaluate on test set ──
    print(f"\n{'─' * 60}")
    print("  Evaluating on test set")
    print(f"{'─' * 60}")

    model.load_state_dict(torch.load(UNET_WEIGHTS, map_location=DEVICE))
    model.eval()

    test_dice = 0.0
    test_iou = 0.0
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Test"):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            pred = model(images)
            test_dice += dice_coefficient(pred, masks)
            test_iou += iou_score(pred, masks)

    test_dice /= len(test_loader)
    test_iou /= len(test_loader)

    print(f"\nTest Dice: {test_dice:.4f} | Test IoU: {test_iou:.4f}")
    print(f"Weights saved → {UNET_WEIGHTS}")
    print("=" * 60)


if __name__ == "__main__":
    main()
