# Skin Lesion Detector

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-green)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

## Overview

An AI-assisted skin lesion detection and classification system built for **educational use**. Designed for a university teacher and student to develop, learn from, and experiment with together.

The system takes a dermoscopic skin image as input and runs it through **3 sequential PyTorch models** to produce a diagnosis with risk assessment.

**What this project IS**: An educational tool for learning computer vision, deep learning, and medical image analysis.

**What this project is NOT**: A medical diagnostic tool. It should never be used for clinical decision-making.

## System Architecture

```
[Skin Image] → [YOLO v8n Detection] → [U-Net Segmentation] → [CNN 7-Class Diagnosis]
                    │                        │                         │
                Bounding box            Binary mask              Class probabilities
                                                                       │
                                                                 [Risk Badge]
                                                                       │
                                                              [Results UI + Report]
```

**YOLO v8-nano** (Ultralytics, COCO pretrained): Detects the lesion location in the image and outputs a bounding box. Used as-is — no fine-tuning required.

**U-Net** (Custom PyTorch, HuggingFace pretrained): Segments the lesion pixels within the detected region, producing a binary mask that separates lesion from healthy skin.

**CNN — MobileNetV3-Small** (torchvision, ImageNet pretrained): Classifies the lesion into one of 7 HAM10000 diagnostic classes. Outputs per-class probabilities.

**Primary output**: 7-class diagnosis (e.g., "Melanoma") with per-class probability bars.
**Secondary output**: Derived risk badge (Low / Medium / High) based on the diagnosed class.

## Flow Diagram

```mermaid
flowchart TD
    A["📷 Upload Skin Image"] --> B["YOLOv8-nano\nObject Detection"]
    B -->|Bounding Box| C{"Lesion\nDetected?"}
    C -->|No| D["Use Full Image\nas Fallback"]
    C -->|Yes| E["Crop Lesion\nRegion"]
    D --> F
    E --> F["U-Net\nSegmentation"]
    F -->|Binary Mask| G["Overlay Mask\non Image"]
    F --> H["MobileNetV3-Small\nClassification"]
    H -->|Class Probabilities| I["Map to Diagnosis\n7 HAM10000 Classes"]
    I --> J{"Risk Level\nAssignment"}
    J -->|"mel"| K["🔴 High Risk"]
    J -->|"bcc / akiec"| L["🟠 Medium Risk"]
    J -->|"nv / bkl / df / vasc"| M["🟢 Low Risk"]
    K --> N["Generate Results"]
    L --> N
    M --> N
    G --> N
    N --> O["Grad-CAM\nHeatmap"]
    N --> P["Probability\nBar Chart"]
    N --> Q["Feature\nExtraction"]
    O --> R["📊 Results Dashboard\nStreamlit / Flask"]
    P --> R
    Q --> R

    style A fill:#4A90D9,color:#fff
    style B fill:#E8745A,color:#fff
    style F fill:#E8745A,color:#fff
    style H fill:#E8745A,color:#fff
    style K fill:#D9534F,color:#fff
    style L fill:#F0AD4E,color:#fff
    style M fill:#5CB85C,color:#fff
    style R fill:#4A90D9,color:#fff
```

## Project Structure

```
skin-lesion-detector/
│
├── streamlit_app.py              # PRIMARY entry point — Streamlit demo UI
├── run_flask.py                  # Flask production server entry point
├── config.py                     # ALL constants, paths, hyperparameters
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── STUDENT_GUIDE.md              # Beginner-friendly learning guide
├── .gitignore                    # Git ignore rules
│
├── .vscode/
│   └── launch.json               # VS Code one-click launch configurations
│
├── scripts/
│   └── download_models.py        # Downloads ALL pretrained weights
│
├── models/
│   ├── __init__.py               # Exports UNet, SkinCNN
│   ├── unet.py                   # U-Net segmentation network
│   ├── cnn.py                    # MobileNetV3-Small classifier
│   └── weights/                  # Model weight files (git-ignored)
│       └── .gitkeep
│
├── pipeline/
│   ├── __init__.py               # Exports SkinLesionPipeline
│   ├── detector.py               # YOLO detection wrapper
│   ├── segmentor.py              # U-Net segmentation wrapper
│   ├── classifier.py             # CNN classification wrapper
│   └── pipeline.py               # Orchestrates all 3 models
│
├── utils/
│   ├── __init__.py               # Exports all utility functions
│   ├── gradcam.py                # Grad-CAM visualisation
│   ├── features.py               # OpenCV lesion feature extraction
│   ├── visualisation.py          # Bounding boxes, overlays, base64
│   ├── dataset.py                # HAM10000Dataset + helpers
│   └── transforms.py             # All torchvision transforms
│
├── training/
│   ├── __init__.py
│   ├── scratch/
│   │   ├── __init__.py
│   │   ├── train_unet.py         # Train U-Net from scratch
│   │   └── train_cnn.py          # Train CNN from scratch
│   ├── finetune/
│   │   ├── __init__.py
│   │   ├── finetune_unet.py      # Fine-tune pretrained U-Net
│   │   └── finetune_cnn.py       # Fine-tune pretrained CNN
│   └── evaluate.py               # Evaluate U-Net or CNN
│
├── flask_app/
│   ├── __init__.py               # Flask app factory
│   ├── routes.py                 # Flask routes
│   ├── templates/                # Jinja2 HTML templates
│   │   ├── base.html
│   │   ├── index.html
│   │   └── result.html
│   └── static/
│       ├── css/style.css
│       └── js/main.js
│
├── notebooks/
│   ├── 01_EDA.ipynb              # Exploratory data analysis
│   ├── 02_train_unet.ipynb       # U-Net training notebook
│   ├── 03_train_cnn.ipynb        # CNN training notebook
│   └── 04_inference_demo.ipynb   # Full pipeline demo
│
└── tests/
    ├── __init__.py
    ├── test_models.py            # Model architecture tests
    ├── test_pipeline.py          # Pipeline integration tests
    └── test_utils.py             # Utility function tests
```

## Quick Start

### Prerequisites

- Python 3.10+
- pip
- Git
- ~4 GB disk space for the HAM10000 dataset
- Recommended: VS Code with the Python extension

### 1. Clone

```bash
git clone https://github.com/YOUR_USERNAME/skin-lesion-detector.git
cd skin-lesion-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note**: TensorFlow is optional — only needed for U-Net weight transfer in `scripts/download_models.py`. The entire project runs without it. To enable: `pip install tensorflow>=2.13.0`

### 3. Download pretrained models

**This is the first thing to run after installing dependencies.**

```bash
python scripts/download_models.py
```

This downloads:
- **YOLOv8n** (~6 MB) from Ultralytics → `models/weights/yolov8n.pt`
- **U-Net** (~50 MB) from HuggingFace → `models/weights/unet_pretrained.pth`
- **CNN** (~10 MB) from torchvision → `models/weights/cnn_pretrained.pth`

Expected output:

```
============================================================
  MODEL DOWNLOAD COMPLETE — STATUS REPORT
============================================================
  YOLO v8n  │ READY — no fine-tuning needed
  U-Net     │ PRETRAINED (N layers transferred from HuggingFace)
  CNN       │ IMAGENET PRETRAINED — fine-tuning on HAM10000 required
============================================================
```

### 4. Download HAM10000 dataset

1. Create an account at https://www.kaggle.com
2. Accept dataset terms at: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
3. Click "Download" and extract the zip
4. Arrange files into:

```
data/
├── images/                  ← all .jpg files (10,015 images)
├── masks/                   ← all _segmentation.png files
└── HAM10000_metadata.csv
```

Dataset size: ~2.8 GB. Accept the Kaggle terms of use.

### 5. Fine-tune models (recommended for good accuracy)

**Fine-tune U-Net segmentation** (~2-3 hrs CPU, ~45 min GPU):

```bash
python training/finetune/finetune_unet.py \
       --img_dir data/images --mask_dir data/masks
```

**Fine-tune CNN classifier** (~1-2 hrs CPU, ~30 min GPU):

```bash
python training/finetune/finetune_cnn.py \
       --img_dir data/images \
       --meta_csv data/HAM10000_metadata.csv
```

Or train from scratch:

```bash
python training/scratch/train_unet.py --img_dir data/images --mask_dir data/masks
python training/scratch/train_cnn.py  --img_dir data/images --meta_csv data/HAM10000_metadata.csv
```

### 6a. Run Streamlit demo (VS Code)

```bash
streamlit run streamlit_app.py
```

Or: VS Code Run panel → "▶ Streamlit Demo"

Opens: http://localhost:8501

### 6b. Run Flask app (production)

```bash
python run_flask.py
```

Or: VS Code Run panel → "▶ Flask Production App"

Opens: http://localhost:5000

## Pretrained Models

| Model | Source | Pretrained On | Notes |
|-------|--------|---------------|-------|
| YOLO v8n | Ultralytics | COCO | Ready to use as-is |
| U-Net | DevBhuyan/HuggingFace | ISIC 2016/17 | Fine-tune recommended |
| CNN | torchvision ImageNet | ImageNet | Fine-tuning required |

## HAM10000 Dataset — 7 Classes

| Code | Full Name | Approx. Count | Risk Level |
|------|-----------|---------------|------------|
| akiec | Actinic Keratoses | 327 | Medium |
| bcc | Basal Cell Carcinoma | 514 | Medium |
| bkl | Benign Keratosis | 1,099 | Low |
| df | Dermatofibroma | 115 | Low |
| mel | Melanoma | 1,113 | **High** |
| nv | Melanocytic Nevi | 6,705 | Low |
| vasc | Vascular Lesion | 142 | Low |

## Training Options

| Script | Purpose | When to use | Saves to |
|--------|---------|-------------|----------|
| `training/scratch/train_unet.py` | Train U-Net from zero | No pretrained weights available | `unet_pretrained.pth` |
| `training/scratch/train_cnn.py` | Train CNN from zero | Fresh start with ImageNet backbone | `cnn_pretrained.pth` |
| `training/finetune/finetune_unet.py` | Improve U-Net weights | Have pretrained weights, want better accuracy | `unet_finetuned.pth` |
| `training/finetune/finetune_cnn.py` | Improve CNN weights | Have pretrained weights, want better accuracy | `cnn_finetuned.pth` |

## Streamlit vs Flask

| Feature | Streamlit | Flask |
|---------|-----------|-------|
| Ease of setup | Very easy — one command | Moderate |
| Suitable for | Demos, prototyping, education | Production deployment |
| Customisation | Limited layout options | Full HTML/CSS/JS control |
| Deployment | Streamlit Cloud | Any WSGI server |

## Results

| Model | Metric | Pretrained only | After fine-tuning |
|-------|--------|-----------------|-------------------|
| U-Net | Dice | TBD | TBD |
| U-Net | IoU | TBD | TBD |
| CNN | Accuracy | TBD | TBD |
| CNN | Weighted F1 | TBD | TBD |

## Running Tests

```bash
pytest tests/ -v
```

## File Reference

| File Path | Purpose |
|-----------|---------|
| `config.py` | All constants, paths, hyperparameters |
| `streamlit_app.py` | Streamlit demo UI |
| `run_flask.py` | Flask server entry point |
| `scripts/download_models.py` | Download all pretrained weights |
| `models/unet.py` | U-Net segmentation architecture |
| `models/cnn.py` | MobileNetV3 classification architecture |
| `pipeline/pipeline.py` | End-to-end analysis orchestrator |
| `pipeline/detector.py` | YOLO detection wrapper |
| `pipeline/segmentor.py` | U-Net segmentation wrapper |
| `pipeline/classifier.py` | CNN classification wrapper |
| `utils/transforms.py` | Image preprocessing transforms |
| `utils/dataset.py` | HAM10000 dataset loader |
| `utils/features.py` | Lesion feature extraction |
| `utils/visualisation.py` | Image annotation utilities |
| `utils/gradcam.py` | Grad-CAM heatmap generation |
| `training/scratch/train_unet.py` | Train U-Net from scratch |
| `training/scratch/train_cnn.py` | Train CNN from scratch |
| `training/finetune/finetune_unet.py` | Fine-tune U-Net |
| `training/finetune/finetune_cnn.py` | Fine-tune CNN |
| `training/evaluate.py` | Model evaluation |

## Disclaimer

This tool is for **EDUCATIONAL USE ONLY**. It is **NOT** a medical diagnostic tool. Never use it for clinical decision-making. Always consult a qualified dermatologist for skin concerns.

## License

MIT
