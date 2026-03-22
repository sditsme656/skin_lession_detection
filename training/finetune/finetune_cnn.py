"""
Fine-tune CNN classifier from pretrained weights on HAM10000.

Usage:
    python training/finetune/finetune_cnn.py \
        --img_dir data/images --meta_csv data/HAM10000_metadata.csv \
        [--epochs 10] [--lr 1e-5] \
        [--weights models/weights/cnn_pretrained.pth]

Saves best fine-tuned weights to models/weights/cnn_finetuned.pth.
Never overwrites the original pretrained weights.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import (
    DEVICE,
    NUM_CLASSES,
    CLASS_NAMES,
    CLASS_LABELS,
    CNN_FT_EPOCHS,
    CNN_FT_LR,
    CNN_FT_LAYERS,
    CNN_BATCH,
    CNN_WEIGHTS,
    CNN_FINETUNED,
)
from models.cnn import SkinCNN
from utils.dataset import load_metadata, split_dataset, HAM10000Dataset
from utils.transforms import get_cnn_train_transform, get_cnn_val_transform


def main() -> None:
    """Fine-tune CNN from pretrained weights."""
    parser = argparse.ArgumentParser(description="Fine-tune CNN")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--meta_csv", type=str, required=True, help="Path to HAM10000_metadata.csv")
    parser.add_argument("--epochs", type=int, default=CNN_FT_EPOCHS, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=CNN_FT_LR, help="Learning rate")
    parser.add_argument("--weights", type=str, default=str(CNN_WEIGHTS), help="Path to pretrained weights")
    args = parser.parse_args()

    weights_path = Path(args.weights)

    print("=" * 60)
    print("  Fine-tuning CNN FROM PRETRAINED WEIGHTS")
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
        print("  python scripts/download_models.py")
        print("  python training/scratch/train_cnn.py \\")
        print("         --img_dir data/images --meta_csv data/HAM10000_metadata.csv")
        sys.exit(1)

    # Load model with pretrained weights
    model = SkinCNN(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    print(f"Loaded weights from: {weights_path}")

    # Load and split data
    df = load_metadata(args.meta_csv)
    train_df, val_df, test_df = split_dataset(df)

    train_ds = HAM10000Dataset(
        train_df, args.img_dir,
        transform=get_cnn_train_transform(), mode="classification",
    )
    val_ds = HAM10000Dataset(
        val_df, args.img_dir,
        transform=get_cnn_val_transform(), mode="classification",
    )
    test_ds = HAM10000Dataset(
        test_df, args.img_dir,
        transform=get_cnn_val_transform(), mode="classification",
    )

    train_loader = DataLoader(train_ds, batch_size=CNN_BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=CNN_BATCH, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=CNN_BATCH, shuffle=False, num_workers=0)

    # Class weights for imbalanced data
    class_weights = compute_class_weight(
        "balanced",
        classes=np.arange(NUM_CLASSES),
        y=train_df["dx"].map(lambda x: CLASS_NAMES.index(x)).values,
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    # Skip Phase 1 — head already initialised from pretrained weights
    # Directly unfreeze top layers for fine-tuning
    model.unfreeze_top(CNN_FT_LAYERS)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
    )

    best_acc = 0.0
    patience_counter = 0
    early_stop_patience = 5

    print(f"\n{'─' * 60}")
    print("  Fine-tuning started (backbone partially unfrozen)")
    print(f"{'─' * 60}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_acc = correct / total
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Loss {train_loss:.4f} | Val Acc {val_acc:.2%}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), CNN_FINETUNED)
            print(f"  → Best model saved (Acc: {best_acc:.2%})")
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

    model.load_state_dict(torch.load(CNN_FINETUNED, map_location=DEVICE))
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Test"):
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    target_names = [CLASS_LABELS[c] for c in CLASS_NAMES]
    print("\n" + classification_report(
        all_labels, all_preds, target_names=target_names, digits=4
    ))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(f"{'':>20}", end="")
    for name in CLASS_NAMES:
        print(f"{name:>8}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:>20}", end="")
        for val in row:
            print(f"{val:>8}", end="")
        print()

    print(f"\nPretrained : {CNN_WEIGHTS}")
    print(f"Finetuned  : {CNN_FINETUNED}  ← pipeline will use this automatically")
    print("=" * 60)


if __name__ == "__main__":
    main()
