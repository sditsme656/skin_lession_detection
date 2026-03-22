"""
Fine-tune U-Net segmentation model from pretrained weights.

Usage:
    python training/finetune/finetune_unet.py \
        --img_dir data/images --mask_dir data/masks \
        [--epochs 15] [--lr 5e-5] \
        [--weights models/weights/unet_pretrained.pth]

Saves best fine-tuned weights to models/weights/unet_finetuned.pth.
Never overwrites the original pretrained weights.
"""

import sys
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import (
    DEVICE,
    UNET_FT_EPOCHS,
    UNET_FT_LR,
    UNET_BATCH,
    UNET_WEIGHTS,
    UNET_FINETUNED,
    UNET_MASK_THRESHOLD,
)
from models.unet import UNet
from utils.dataset import split_dataset, HAM10000Dataset
from utils.transforms import get_unet_train_transform, get_unet_val_transform

# Reuse dice functions from scratch training
from training.scratch.train_unet import dice_loss, dice_coefficient, iou_score


def main() -> None:
    """Fine-tune U-Net from pretrained weights."""
    parser = argparse.ArgumentParser(description="Fine-tune U-Net")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to mask directory")
    parser.add_argument("--epochs", type=int, default=UNET_FT_EPOCHS, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=UNET_FT_LR, help="Learning rate")
    parser.add_argument("--weights", type=str, default=str(UNET_WEIGHTS), help="Path to pretrained weights")
    args = parser.parse_args()

    weights_path = Path(args.weights)

    print("=" * 60)
    print("  Fine-tuning U-Net FROM PRETRAINED WEIGHTS")
    print("=" * 60)
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  LR         : {args.lr}")
    print(f"  Weights    : {weights_path}")
    print("=" * 60)

    # Verify weights exist
    if not weights_path.exists():
        print(f"\nERROR: Weights not found at {weights_path}")
        print("Run download_models.py first, or train from scratch:")
        print("  python training/scratch/train_unet.py \\")
        print("         --img_dir data/images --mask_dir data/masks")
        sys.exit(1)

    # Load model with pretrained weights
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    print(f"Loaded weights from: {weights_path}")

    # Build dataset from available images+masks
    mask_dir = Path(args.mask_dir)
    img_dir = Path(args.img_dir)

    image_ids = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        image_id = img_path.stem
        mask_candidates = [
            mask_dir / f"{image_id}_segmentation.png",
            mask_dir / f"{image_id}.png",
            mask_dir / f"{image_id}_mask.png",
        ]
        if any(m.exists() for m in mask_candidates):
            image_ids.append(image_id)

    if len(image_ids) == 0:
        print("ERROR: No images with matching masks found.")
        sys.exit(1)

    print(f"\nFound {len(image_ids)} images with masks")
    df = pd.DataFrame({"image_id": image_ids, "dx": ["nv"] * len(image_ids)})
    train_df, val_df, test_df = split_dataset(df)

    train_ds = HAM10000Dataset(
        train_df, args.img_dir, args.mask_dir,
        transform=get_unet_train_transform(), mode="segmentation",
    )
    val_ds = HAM10000Dataset(
        val_df, args.img_dir, args.mask_dir,
        transform=get_unet_val_transform(), mode="segmentation",
    )
    test_ds = HAM10000Dataset(
        test_df, args.img_dir, args.mask_dir,
        transform=get_unet_val_transform(), mode="segmentation",
    )

    train_loader = DataLoader(train_ds, batch_size=UNET_BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=UNET_BATCH, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=UNET_BATCH, shuffle=False, num_workers=0)

    bce_loss = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_dice = 0.0
    patience_counter = 0
    early_stop_patience = 7

    print(f"\n{'─' * 60}")
    print("  Fine-tuning started")
    print(f"{'─' * 60}\n")

    for epoch in range(1, args.epochs + 1):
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

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), UNET_FINETUNED)
            print(f"  → Best model saved (Dice: {best_dice:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # ── Evaluate on test set ──
    print(f"\n{'─' * 60}")
    print("  Evaluating fine-tuned model on test set")
    print(f"{'─' * 60}")

    model.load_state_dict(torch.load(UNET_FINETUNED, map_location=DEVICE))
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

    print(f"\nPretrained : {UNET_WEIGHTS}")
    print(f"Finetuned  : {UNET_FINETUNED}  ← pipeline will use this automatically")
    print(f"Test Dice  : {test_dice:.4f}")
    print(f"Test IoU   : {test_iou:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
