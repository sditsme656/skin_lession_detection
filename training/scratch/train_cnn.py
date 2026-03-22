"""
Train CNN classifier from scratch on HAM10000 (7-class skin lesion diagnosis).

Usage:
    python training/scratch/train_cnn.py \
        --img_dir data/images --meta_csv data/HAM10000_metadata.csv \
        [--epochs 20] [--batch 16]

Two-phase training:
  Phase 1: Train classification head only (backbone frozen)
  Phase 2: Fine-tune top backbone layers with low learning rate

Saves best weights to models/weights/cnn_pretrained.pth based on
validation accuracy. Includes early stopping.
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
    CNN_EPOCHS,
    CNN_BATCH,
    CNN_LR_HEAD,
    CNN_LR_FINETUNE,
    CNN_FINETUNE_LAYERS,
    CNN_WEIGHTS,
)
from models.cnn import SkinCNN
from utils.dataset import load_metadata, split_dataset, HAM10000Dataset
from utils.transforms import get_cnn_train_transform, get_cnn_val_transform


def main() -> None:
    """Main two-phase training loop for CNN classifier."""
    parser = argparse.ArgumentParser(description="Train CNN from scratch")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--meta_csv", type=str, required=True, help="Path to HAM10000_metadata.csv")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS, help="Total number of epochs")
    parser.add_argument("--batch", type=int, default=CNN_BATCH, help="Batch size")
    args = parser.parse_args()

    print("=" * 60)
    print("  Training CNN FROM SCRATCH (7-class HAM10000)")
    print("=" * 60)
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch}")
    print(f"  Images     : {args.img_dir}")
    print(f"  Metadata   : {args.meta_csv}")
    print("=" * 60)

    # Load and split data
    df = load_metadata(args.meta_csv)
    train_df, val_df, test_df = split_dataset(df)

    # Datasets
    train_ds = HAM10000Dataset(
        train_df, args.img_dir,
        transform=get_cnn_train_transform(),
        mode="classification",
    )
    val_ds = HAM10000Dataset(
        val_df, args.img_dir,
        transform=get_cnn_val_transform(),
        mode="classification",
    )
    test_ds = HAM10000Dataset(
        test_df, args.img_dir,
        transform=get_cnn_val_transform(),
        mode="classification",
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    # Compute class weights to handle class imbalance
    class_weights = compute_class_weight(
        "balanced",
        classes=np.arange(NUM_CLASSES),
        y=train_df["dx"].map(lambda x: CLASS_NAMES.index(x)).values,
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    # Model and loss
    model = SkinCNN(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    best_acc = 0.0
    patience_counter = 0
    early_stop_patience = 5

    # ── Phase 1: Train head only ──
    phase1_epochs = min(10, args.epochs)

    print(f"\n{'─' * 60}")
    print("  Phase 1/2 — Training classification head (backbone frozen)")
    print(f"{'─' * 60}")

    model.freeze_backbone()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CNN_LR_HEAD,
    )

    for epoch in range(1, phase1_epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"P1 Epoch {epoch}/{phase1_epochs}"):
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
            f"Epoch {epoch} | Phase 1 | "
            f"Loss {train_loss:.4f} | Val Acc {val_acc:.2%}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), CNN_WEIGHTS)
            print(f"  → Best model saved (Acc: {best_acc:.2%})")
            patience_counter = 0
        else:
            patience_counter += 1

    # ── Phase 2: Fine-tune top layers ──
    remaining_epochs = args.epochs - phase1_epochs

    if remaining_epochs > 0:
        print(f"\n{'─' * 60}")
        print("  Phase 2/2 — Fine-tuning top layers (backbone partially unfrozen)")
        print(f"{'─' * 60}")

        model.unfreeze_top(CNN_FINETUNE_LAYERS)
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=CNN_LR_FINETUNE,
        )
        patience_counter = 0

        for epoch in range(1, remaining_epochs + 1):
            model.train()
            train_loss = 0.0
            for images, labels in tqdm(train_loader, desc=f"P2 Epoch {epoch}/{remaining_epochs}"):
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
                f"Epoch {epoch} | Phase 2 | "
                f"Loss {train_loss:.4f} | Val Acc {val_acc:.2%}"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), CNN_WEIGHTS)
                print(f"  → Best model saved (Acc: {best_acc:.2%})")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    print(f"\nEarly stopping (no improvement for {early_stop_patience} epochs)")
                    break

    # ── Evaluate on test set ──
    print(f"\n{'─' * 60}")
    print("  Evaluating on test set")
    print(f"{'─' * 60}")

    model.load_state_dict(torch.load(CNN_WEIGHTS, map_location=DEVICE))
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

    # Confusion matrix as text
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

    print(f"\nWeights saved → {CNN_WEIGHTS}")
    print("=" * 60)


if __name__ == "__main__":
    main()
