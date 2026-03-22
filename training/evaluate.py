"""
Evaluate trained U-Net or CNN models on a test dataset.

Usage:
    python training/evaluate.py --model unet \
        --weights models/weights/unet_finetuned.pth \
        --img_dir data/images --mask_dir data/masks

    python training/evaluate.py --model cnn \
        --weights models/weights/cnn_finetuned.pth \
        --img_dir data/images --meta_csv data/HAM10000_metadata.csv

Produces evaluation metrics and saves visualisation images.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DEVICE,
    NUM_CLASSES,
    CLASS_NAMES,
    CLASS_LABELS,
    UNET_BATCH,
    CNN_BATCH,
    UNET_MASK_THRESHOLD,
)
from models.unet import UNet
from models.cnn import SkinCNN
from utils.transforms import get_unet_val_transform, get_cnn_val_transform


def evaluate_unet(args) -> None:
    """Evaluate U-Net segmentation model."""
    import pandas as pd
    import matplotlib.pyplot as plt
    from utils.dataset import split_dataset, HAM10000Dataset
    from training.scratch.train_unet import dice_coefficient, iou_score

    print("=" * 60)
    print("  Evaluating U-Net Segmentation")
    print("=" * 60)

    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(args.weights, map_location=DEVICE))
    model.eval()
    print(f"Loaded weights from: {args.weights}")

    # Build dataset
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

    df = pd.DataFrame({"image_id": image_ids, "dx": ["nv"] * len(image_ids)})
    _, _, test_df = split_dataset(df)

    test_ds = HAM10000Dataset(
        test_df, args.img_dir, args.mask_dir,
        transform=get_unet_val_transform(), mode="segmentation",
    )
    test_loader = DataLoader(test_ds, batch_size=UNET_BATCH, shuffle=False, num_workers=0)

    # Metrics
    total_dice = 0.0
    total_iou = 0.0
    total_pixel_acc = 0.0
    n_batches = 0

    sample_images = []
    sample_masks_true = []
    sample_masks_pred = []

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            pred = model(images)

            total_dice += dice_coefficient(pred, masks)
            total_iou += iou_score(pred, masks)

            # Pixel accuracy
            pred_bin = (pred > UNET_MASK_THRESHOLD).float()
            correct_pixels = (pred_bin == masks).float().mean().item()
            total_pixel_acc += correct_pixels
            n_batches += 1

            # Collect samples for visualisation
            if len(sample_images) < 5:
                for i in range(min(5 - len(sample_images), images.size(0))):
                    sample_images.append(images[i].cpu())
                    sample_masks_true.append(masks[i, 0].cpu().numpy())
                    sample_masks_pred.append(pred[i, 0].cpu().numpy())

    avg_dice = total_dice / n_batches
    avg_iou = total_iou / n_batches
    avg_pixel_acc = total_pixel_acc / n_batches

    print(f"\n{'─' * 40}")
    print(f"  Dice Coefficient : {avg_dice:.4f}")
    print(f"  IoU (Jaccard)    : {avg_iou:.4f}")
    print(f"  Pixel Accuracy   : {avg_pixel_acc:.4f}")
    print(f"{'─' * 40}")

    # Save 5-prediction visualisation
    n_samples = min(5, len(sample_images))
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    from config import IMAGENET_MEAN, IMAGENET_STD

    for i in range(n_samples):
        # Denormalise image for display
        img = sample_images[i].clone()
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        img = img * std + mean
        img = torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()

        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(sample_masks_true[i], cmap="gray")
        axes[i, 1].set_title("True Mask")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(sample_masks_pred[i], cmap="gray")
        axes[i, 2].set_title("Predicted Mask")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig("evaluate_unet.png", dpi=150)
    print(f"Visualisation saved → evaluate_unet.png")
    print("=" * 60)


def evaluate_cnn(args) -> None:
    """Evaluate CNN classification model."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix
    from utils.dataset import load_metadata, split_dataset, HAM10000Dataset

    print("=" * 60)
    print("  Evaluating CNN Classifier")
    print("=" * 60)

    model = SkinCNN(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(args.weights, map_location=DEVICE))
    model.eval()
    print(f"Loaded weights from: {args.weights}")

    df = load_metadata(args.meta_csv)
    _, _, test_df = split_dataset(df)

    test_ds = HAM10000Dataset(
        test_df, args.img_dir,
        transform=get_cnn_val_transform(), mode="classification",
    )
    test_loader = DataLoader(test_ds, batch_size=CNN_BATCH, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    target_names = [CLASS_LABELS[c] for c in CLASS_NAMES]

    # Classification report
    report = classification_report(
        all_labels, all_preds, target_names=target_names, digits=4
    )
    print(f"\n{report}")

    # Accuracy
    accuracy = (all_preds == all_labels).mean()
    print(f"Overall Accuracy: {accuracy:.4f}")

    # Confusion matrix heatmap
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("CNN Classification — Confusion Matrix")
    plt.tight_layout()
    plt.savefig("evaluate_cnn.png", dpi=150)
    print(f"Confusion matrix saved → evaluate_cnn.png")
    print("=" * 60)


def main() -> None:
    """Parse arguments and run the appropriate evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate U-Net or CNN")
    parser.add_argument("--model", type=str, required=True, choices=["unet", "cnn"],
                        help="Model to evaluate: unet or cnn")
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--mask_dir", type=str, default=None,
                        help="Path to mask directory (required for unet)")
    parser.add_argument("--meta_csv", type=str, default=None,
                        help="Path to metadata CSV (required for cnn)")
    args = parser.parse_args()

    if args.model == "unet":
        if not args.mask_dir:
            print("ERROR: --mask_dir is required for U-Net evaluation")
            sys.exit(1)
        evaluate_unet(args)
    elif args.model == "cnn":
        if not args.meta_csv:
            print("ERROR: --meta_csv is required for CNN evaluation")
            sys.exit(1)
        evaluate_cnn(args)


if __name__ == "__main__":
    main()
