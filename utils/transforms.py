"""
Image transforms for training, validation, and inference.

All image sizes and normalisation values are imported from config.py.
Each function returns a torchvision.transforms.Compose pipeline.

Training transforms include data augmentation (flips, rotations, colour jitter)
to improve model generalisation. Validation and inference transforms only
resize and normalise — no augmentation, so results are deterministic.
"""

from torchvision import transforms

from config import (
    UNET_IMG_SIZE,
    CNN_IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def get_unet_train_transform() -> transforms.Compose:
    """Training transform for U-Net segmentation with data augmentation.

    Returns:
        Compose pipeline: ToPILImage -> Resize -> augmentation -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((UNET_IMG_SIZE, UNET_IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_unet_val_transform() -> transforms.Compose:
    """Validation/test transform for U-Net — no augmentation.

    Returns:
        Compose pipeline: ToPILImage -> Resize -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((UNET_IMG_SIZE, UNET_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_cnn_train_transform() -> transforms.Compose:
    """Training transform for CNN classifier with data augmentation.

    Returns:
        Compose pipeline: ToPILImage -> Resize -> augmentation -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((CNN_IMG_SIZE, CNN_IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_cnn_val_transform() -> transforms.Compose:
    """Validation/test transform for CNN — no augmentation.

    Returns:
        Compose pipeline: ToPILImage -> Resize -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((CNN_IMG_SIZE, CNN_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_inference_transform(size: int) -> transforms.Compose:
    """Generic inference transform — resize, tensor, normalise.

    Args:
        size: Target image size (both height and width).

    Returns:
        Compose pipeline: ToPILImage -> Resize -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
