"""
Download and prepare all pretrained model weights.

Run this script FIRST after cloning the repository:
    python scripts/download_models.py

It downloads:
  1. YOLOv8n — from Ultralytics (COCO pretrained, used as-is)
  2. U-Net   — from HuggingFace DevBhuyan/Skin-Lesion-Segmentation
               Attempts Keras-to-PyTorch weight transfer if TensorFlow installed
  3. CNN     — MobileNetV3-Small with ImageNet weights from torchvision

Each model gets a sanity check (dummy forward pass) before saving.
A full status report is printed at the end.
"""

# ── STEP 1: Setup ──────────────────────────────────────────────────────────
import sys
import shutil

import numpy as np
import torch
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    WEIGHTS_DIR,
    YOLO_MODEL_NAME,
    UNET_HF_REPO,
    UNET_HF_FILENAME,
    UNET_WEIGHTS,
    CNN_WEIGHTS,
    NUM_CLASSES,
    DEVICE,
)
from models.unet import UNet
from models.cnn import SkinCNN

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


yolo_status = unet_status = cnn_status = "UNKNOWN"


# ── STEP 2: YOLO ──────────────────────────────────────────────────────────
section("Step 1 of 3 — YOLO v8n (Ultralytics)")
print("Source : Ultralytics official COCO pretrained")
print("Action : Auto-download on first ultralytics call")

from ultralytics import YOLO

print("Downloading YOLOv8n.pt ...")
model_yolo = YOLO(YOLO_MODEL_NAME)   # downloads to cwd by default

# Move downloaded file into weights dir
src = Path(YOLO_MODEL_NAME)
dst = WEIGHTS_DIR / YOLO_MODEL_NAME
if src.exists() and not dst.exists():
    shutil.move(str(src), str(dst))
    print(f"Moved   → {dst}")
elif dst.exists():
    print(f"Already at {dst}")

# Sanity check — dummy inference
dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
results = model_yolo(dummy_img, verbose=False)
print("Sanity  : PASSED ✓  (dummy inference returned no errors)")
yolo_status = "READY — no fine-tuning needed"


# ── STEP 3: U-Net (HuggingFace) ───────────────────────────────────────────
section("Step 2 of 3 — U-Net Segmentation (HuggingFace)")
print(f"Source  : https://huggingface.co/{UNET_HF_REPO}")
print("Model   : Skin lesion segmentation")
print("Metrics : 98.06% accuracy, 90.86 Jaccard Index (ISIC 2016/2017)")
print("Format  : Keras .h5 — will attempt PyTorch weight transfer")
print()

from huggingface_hub import hf_hub_download

try:
    h5_path = hf_hub_download(
        repo_id=UNET_HF_REPO,
        filename=UNET_HF_FILENAME,
        local_dir=str(WEIGHTS_DIR / "hf_cache"),
        local_dir_use_symlinks=False,
    )
    print(f"Downloaded .h5 → {h5_path}")

    unet = UNet()

    try:
        import tensorflow as tf

        print("TensorFlow found — attempting Conv2D weight transfer...")
        keras_model = tf.keras.models.load_model(h5_path, compile=False)
        keras_conv = [
            l
            for l in keras_model.layers
            if isinstance(l, tf.keras.layers.Conv2D) and len(l.get_weights()) > 0
        ]
        pytorch_conv = [
            (n, m)
            for n, m in unet.named_modules()
            if isinstance(m, torch.nn.Conv2d)
        ]

        transferred = 0
        for kl, (pn, pm) in zip(keras_conv, pytorch_conv):
            kw = kl.get_weights()
            # Keras Conv2D weight shape: (H, W, in_ch, out_ch)
            # PyTorch Conv2d weight shape: (out_ch, in_ch, H, W)
            pt_w = torch.tensor(
                kw[0].transpose(3, 2, 0, 1), dtype=torch.float32
            )
            if pt_w.shape == pm.weight.shape:
                pm.weight.data.copy_(pt_w)
                if len(kw) > 1 and pm.bias is not None:
                    pt_b = torch.tensor(kw[1], dtype=torch.float32)
                    if pt_b.shape == pm.bias.shape:
                        pm.bias.data.copy_(pt_b)
                transferred += 1

        torch.save(unet.state_dict(), UNET_WEIGHTS)
        print(f"Transfer: {transferred} Conv2D layers transferred")
        print(f"Saved   → {UNET_WEIGHTS}")
        unet_status = (
            f"PRETRAINED ({transferred} layers transferred from HuggingFace)"
        )

    except ImportError:
        print(
            "TensorFlow not installed — saving U-Net with random initialisation."
        )
        print(
            "TIP: pip install tensorflow  then re-run this script for weight transfer."
        )
        print("OR : run fine-tuning directly:")
        print(
            "     python training/finetune/finetune_unet.py --img_dir ... --mask_dir ..."
        )
        torch.save(unet.state_dict(), UNET_WEIGHTS)
        unet_status = "RANDOM INIT — install TensorFlow or run fine-tuning"

except Exception as e:
    print(f"HuggingFace download error: {e}")
    print("Saving U-Net with random initialisation.")
    print(
        "Run: python training/scratch/train_unet.py --img_dir ... --mask_dir ..."
    )
    unet = UNet()
    torch.save(unet.state_dict(), UNET_WEIGHTS)
    unet_status = "RANDOM INIT — training required"

# Sanity check — dummy forward pass
unet.eval()
with torch.no_grad():
    dummy = torch.zeros(1, 3, 256, 256)
    out = unet(dummy)
assert out.shape == (1, 1, 256, 256), f"Shape error: {out.shape}"
assert (
    0.0 <= out.min().item() and out.max().item() <= 1.0
), "Sigmoid bounds violated"
print("Sanity  : PASSED ✓  shape=(1,1,256,256), values in [0,1]")


# ── STEP 4: CNN (MobileNetV3-Small + ImageNet) ────────────────────────────
section("Step 3 of 3 — CNN Classifier (MobileNetV3-Small)")
print("Source  : torchvision.models — ImageNet ILSVRC1K pretrained")
print(f"Head    : {NUM_CLASSES}-class HAM10000 classifier")
print("Note    : ImageNet weights give strong visual features.")
print(
    "          Fine-tuning on HAM10000 is required for skin lesion accuracy."
)
print()

cnn = SkinCNN(num_classes=NUM_CLASSES)   # downloads ImageNet weights in __init__
torch.save(cnn.state_dict(), CNN_WEIGHTS)
print(f"Saved   → {CNN_WEIGHTS}")

cnn.eval()
with torch.no_grad():
    dummy = torch.zeros(1, 3, 224, 224)
    out = cnn(dummy)
assert out.shape == (1, NUM_CLASSES), f"Shape error: {out.shape}"
print("Sanity  : PASSED ✓  shape=(1,7)")
cnn_status = "IMAGENET PRETRAINED — fine-tuning on HAM10000 required"


# ── STEP 5: Status report ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL DOWNLOAD COMPLETE — STATUS REPORT")
print("=" * 60)
print(f"  YOLO v8n  │ {yolo_status}")
print(f"  U-Net     │ {unet_status}")
print(f"  CNN       │ {cnn_status}")
print("=" * 60)
print()
print("RECOMMENDED NEXT STEPS:")
print()
print("  1. Download HAM10000 dataset (see README.md → Quick Start)")
print()
print("  2. Fine-tune U-Net for skin segmentation:")
print("     python training/finetune/finetune_unet.py \\")
print("            --img_dir data/images --mask_dir data/masks")
print()
print("  3. Fine-tune CNN for 7-class diagnosis:")
print("     python training/finetune/finetune_cnn.py \\")
print("            --img_dir data/images --meta_csv data/HAM10000_metadata.csv")
print()
print("  4. Run the Streamlit demo:")
print("     streamlit run streamlit_app.py")
print("     Then open http://localhost:8501 in your browser")
print()
print("  5. (Later) Run the Flask production app:")
print("     python run_flask.py")
print("     Then open http://localhost:5000 in your browser")
print("=" * 60)
