"""
Configuration file for the Skin Lesion Detector project.

This is the single source of truth for every constant, path, and
hyperparameter used across the entire project. All other modules import
from here — no magic numbers anywhere else.
"""

import torch
from pathlib import Path

# ── Hardware ──────────────────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)   # safe CPU limit on laptops

# ── Weight file paths ─────────────────────────────────────────────────────
WEIGHTS_DIR        = Path("models/weights")
YOLO_MODEL_NAME    = "yolov8n.pt"          # ultralytics auto-downloads this
UNET_WEIGHTS       = WEIGHTS_DIR / "unet_pretrained.pth"    # from HuggingFace
UNET_FINETUNED     = WEIGHTS_DIR / "unet_finetuned.pth"     # after finetune/
CNN_WEIGHTS        = WEIGHTS_DIR / "cnn_pretrained.pth"     # ImageNet backbone
CNN_FINETUNED      = WEIGHTS_DIR / "cnn_finetuned.pth"      # after finetune/

# ── Pretrained model sources ──────────────────────────────────────────────
UNET_HF_REPO       = "DevBhuyan/Skin-Lesion-Segmentation"
UNET_HF_FILENAME   = "model.h5"

# ── Image sizes ───────────────────────────────────────────────────────────
YOLO_IMG_SIZE      = 640
UNET_IMG_SIZE      = 256
CNN_IMG_SIZE       = 224

# ── HAM10000 — 7 classes (alphabetical order = class index 0–6) ──────────
NUM_CLASSES        = 7
CLASS_NAMES        = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_LABELS = {
    "akiec": "Actinic Keratoses",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesion",
}

CLASS_DESCRIPTIONS = {
    "akiec": "Precancerous rough skin patch — monitor closely",
    "bcc":   "Slow-growing skin cancer — requires treatment",
    "bkl":   "Non-cancerous skin growth — usually harmless",
    "df":    "Benign fibrous nodule — usually harmless",
    "mel":   "Dangerous skin cancer — urgent dermatologist review needed",
    "nv":    "Common mole — usually benign, monitor for changes",
    "vasc":  "Blood vessel abnormality — usually benign",
}

# ── Derived risk mapping (7 classes → 3 risk levels) ─────────────────────
RISK_MAP = {
    "nv":    "Low",
    "bkl":   "Low",
    "df":    "Low",
    "vasc":  "Low",
    "bcc":   "Medium",
    "akiec": "Medium",
    "mel":   "High",
}

RISK_COLOURS = {"Low": "green", "Medium": "orange", "High": "red"}

# ── Training — scratch ────────────────────────────────────────────────────
UNET_EPOCHS          = 30
CNN_EPOCHS           = 20
UNET_BATCH           = 8
CNN_BATCH            = 16
UNET_LR              = 1e-4
CNN_LR_HEAD          = 1e-3
CNN_LR_FINETUNE      = 1e-5
CNN_FINETUNE_LAYERS  = 20

# ── Training — fine-tune ──────────────────────────────────────────────────
UNET_FT_EPOCHS       = 15
UNET_FT_LR           = 5e-5
CNN_FT_EPOCHS        = 10
CNN_FT_LR            = 1e-5
CNN_FT_LAYERS        = 20

# ── Inference ─────────────────────────────────────────────────────────────
YOLO_CONF_THRESHOLD  = 0.25
UNET_MASK_THRESHOLD  = 0.5

# ── ImageNet normalisation ────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Flask ─────────────────────────────────────────────────────────────────
FLASK_SECRET_KEY     = "skin-lesion-dev-key-change-in-production"
FLASK_MAX_UPLOAD_MB  = 16
FLASK_UPLOAD_FOLDER  = Path("flask_app/static/uploads")
FLASK_ALLOWED_EXTS   = {"jpg", "jpeg", "png"}
