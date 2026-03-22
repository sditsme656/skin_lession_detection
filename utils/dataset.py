"""
HAM10000 dataset utilities for loading, splitting, and iterating skin lesion data.

The HAM10000 dataset contains 10,015 dermoscopic images of 7 types of skin
lesions. This module provides a PyTorch Dataset class and helper functions
for metadata loading and stratified train/val/test splitting.
"""

import warnings
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import CLASS_NAMES, CLASS_LABELS


class HAM10000Dataset(Dataset):
    """PyTorch Dataset for the HAM10000 skin lesion dataset.

    Supports two modes:
      - 'classification': returns (image_tensor, class_index)
      - 'segmentation':   returns (image_tensor, mask_tensor)

    Args:
        df: DataFrame with at least 'image_id' and 'dx' columns.
        img_dir: Directory containing .jpg image files.
        mask_dir: Directory containing segmentation mask files (for segmentation mode).
        transform: Transform to apply to images.
        mask_transform: Transform to apply to masks (segmentation mode only).
        mode: Either 'classification' or 'segmentation'.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        mask_dir: Optional[str] = None,
        transform: Optional[transforms.Compose] = None,
        mask_transform: Optional[transforms.Compose] = None,
        mode: str = "classification",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.transform = transform
        self.mask_transform = mask_transform
        self.mode = mode

    def __len__(self) -> int:
        """Return number of samples in the dataset."""
        return len(self.df)

    def __getitem__(self, idx: int):
        """Get a single sample.

        Args:
            idx: Sample index.

        Returns:
            For classification: (image_tensor, class_index).
            For segmentation: (image_tensor, mask_tensor).
        """
        row = self.df.iloc[idx]
        image_id = row["image_id"]

        # Load image
        img_path = self.img_dir / f"{image_id}.jpg"
        if not img_path.exists():
            warnings.warn(f"Missing: {img_path}")
            # Return a blank image so training does not crash
            dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
            if self.transform:
                dummy_img = self.transform(dummy_img)
            if self.mode == "classification":
                return dummy_img, 0
            else:
                dummy_mask = torch.zeros(1, 256, 256, dtype=torch.float32)
                return dummy_img, dummy_mask

        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.mode == "classification":
            if self.transform:
                image = self.transform(image)
            class_index = CLASS_NAMES.index(row["dx"])
            return image, class_index

        elif self.mode == "segmentation":
            # Load mask — try common naming patterns
            mask = None
            if self.mask_dir:
                mask_candidates = [
                    self.mask_dir / f"{image_id}_segmentation.png",
                    self.mask_dir / f"{image_id}.png",
                    self.mask_dir / f"{image_id}_mask.png",
                ]
                for mask_path in mask_candidates:
                    if mask_path.exists():
                        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                        break

                if mask is None:
                    warnings.warn(f"Missing: mask for {image_id}")
                    mask = np.zeros(
                        (image.shape[0], image.shape[1]), dtype=np.uint8
                    )

            else:
                mask = np.zeros(
                    (image.shape[0], image.shape[1]), dtype=np.uint8
                )

            if self.transform:
                image = self.transform(image)

            if self.mask_transform:
                mask = self.mask_transform(mask)
            else:
                # Default mask processing: resize, convert to float tensor
                mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 127).astype(np.float32)  # binarise
                mask = torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)

            return image, mask

        else:
            raise ValueError(f"Unknown mode: {self.mode}. Use 'classification' or 'segmentation'.")


def load_metadata(csv_path: str) -> pd.DataFrame:
    """Load and validate HAM10000 metadata CSV.

    Filters rows to only include the 7 recognised diagnostic classes.
    Prints a class distribution table for verification.

    Args:
        csv_path: Path to HAM10000_metadata.csv.

    Returns:
        Cleaned DataFrame with confirmed 'dx' and 'image_id' columns.
    """
    df = pd.read_csv(csv_path)

    # Ensure required columns exist
    assert "dx" in df.columns, f"CSV missing 'dx' column. Found: {list(df.columns)}"
    assert "image_id" in df.columns, f"CSV missing 'image_id' column."

    # Filter to known classes only
    df = df[df["dx"].isin(CLASS_NAMES)].copy()

    # Print distribution table
    print(f"\n{'─'*60}")
    print(f"  HAM10000 Class Distribution ({len(df)} images)")
    print(f"{'─'*60}")
    print(f"  {'dx code':<8} {'Full Name':<25} {'Count':>6} {'Percentage':>10}")
    print(f"  {'─'*8} {'─'*25} {'─'*6} {'─'*10}")

    for code in CLASS_NAMES:
        count = len(df[df["dx"] == code])
        pct = count / len(df) * 100 if len(df) > 0 else 0
        label = CLASS_LABELS[code]
        print(f"  {code:<8} {label:<25} {count:>6} {pct:>9.1f}%")

    print(f"  {'─'*8} {'─'*25} {'─'*6} {'─'*10}")
    print(f"  {'TOTAL':<34} {len(df):>6} {'100.0%':>10}")
    print(f"{'─'*60}\n")

    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split into train, validation, and test sets.

    Stratification ensures each split has the same class distribution
    as the original dataset — critical when classes are imbalanced.

    Args:
        df: DataFrame with 'dx' column.
        test_size: Fraction for the test set.
        val_size: Fraction for the validation set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    from sklearn.model_selection import train_test_split

    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["dx"], random_state=random_state
    )

    # Second split: separate validation from training
    # Adjust val_size relative to train_val portion
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df["dx"],
        random_state=random_state,
    )

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    return train_df, val_df, test_df
