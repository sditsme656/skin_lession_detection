# Student Guide — Understanding This Project

## What is this project? (plain English, no jargon)

This project is a computer program that looks at photos of skin and tries to figure out what type of skin mark (lesion) is in the picture. It uses three AI models working together like an assembly line:

1. The first model finds where the skin mark is in the photo
2. The second model draws a precise outline around the skin mark
3. The third model looks at the skin mark and guesses what type it is

The program then shows you all of this information in a web page, along with a risk level (Low, Medium, or High) to help you understand how serious the skin mark might be.

**Important**: This is a learning project, not a medical tool. It cannot replace a doctor.

## The HAM10000 dataset — what it contains and why it matters

HAM10000 stands for "Human Against Machine with 10,000 training images." It's a dataset collected from dermatology clinics in Austria and Australia containing 10,015 dermoscopic images (photos taken with a special magnifying camera called a dermatoscope) of 7 types of skin lesions.

Each image has been verified by expert dermatologists, which is why we can trust the labels for training our AI. The dataset also includes patient information like age, sex, and where on the body the lesion was found.

**Why it matters**: Medical AI needs high-quality labelled data to learn from. HAM10000 is one of the most widely used skin lesion datasets because it covers multiple lesion types and has been carefully curated by medical professionals.

## The 7 diagnostic classes explained simply

| Code | Full Name | What it means | Risk Level | Why that risk level |
|------|-----------|---------------|------------|---------------------|
| akiec | Actinic Keratoses | Rough, scaly patches caused by sun damage. Can sometimes turn into cancer. | Medium | Precancerous — needs monitoring |
| bcc | Basal Cell Carcinoma | The most common type of skin cancer. Grows slowly and rarely spreads. | Medium | Cancer, but treatable if caught early |
| bkl | Benign Keratosis | Harmless skin growths (like seborrheic keratoses). Very common in older adults. | Low | Not cancerous |
| df | Dermatofibroma | Small, firm bumps. Completely harmless. | Low | Benign growth |
| mel | Melanoma | The most dangerous type of skin cancer. Can spread to other organs if not caught early. | **High** | Potentially life-threatening |
| nv | Melanocytic Nevi | Common moles. Almost everyone has them. Usually harmless. | Low | Benign, but monitor for changes |
| vasc | Vascular Lesion | Abnormalities in blood vessels (like cherry angiomas). Usually harmless. | Low | Benign in most cases |

## The 3 AI models — explained for beginners

### Model 1: YOLO (You Only Look Once)

- **What goes in**: A full skin photo
- **What comes out**: A rectangle (bounding box) around where the lesion is
- **Why we need it**: Before we can analyse a lesion, we need to find it in the photo. The photo might show a large area of skin, and the lesion could be anywhere.
- **What it cannot do**: It cannot tell you what type of lesion it is — it only finds objects in images. It was trained on everyday objects (cars, cats, etc.), not specifically on skin lesions.

### Model 2: U-Net

- **What goes in**: The cropped lesion area (from YOLO)
- **What comes out**: A black-and-white mask where white pixels = lesion, black pixels = healthy skin
- **Why we need it**: The bounding box from YOLO is rough. U-Net draws a precise outline of the lesion boundary, which helps us measure its shape, size, and colour accurately.
- **What it cannot do**: It cannot classify the lesion — it only separates lesion from non-lesion pixels.

### Model 3: CNN (Convolutional Neural Network)

- **What goes in**: The cropped lesion area (from YOLO)
- **What comes out**: 7 probabilities — one for each type of skin lesion
- **Why we need it**: This is the model that actually provides the diagnosis.
- **What it cannot do**: It can only choose from the 7 classes it was trained on. If the image shows something completely different (like a bruise or a tattoo), it will still pick one of the 7 classes.

## Why show 7 classes AND a risk badge?

The 7-class output is detailed but can be confusing for non-experts. A patient might not know the difference between "Actinic Keratoses" and "Benign Keratosis." The risk badge simplifies the information into three easily understood levels:

- **Low Risk** (green): Probably harmless — routine monitoring is fine
- **Medium Risk** (orange): Potentially concerning — see a dermatologist soon
- **High Risk** (red): Potentially dangerous — see a dermatologist urgently

This two-level approach serves both experts (who want the detailed 7-class breakdown) and general users (who want a simple risk indicator).

## What is PyTorch? (for beginners)

PyTorch is an open-source software library created by Facebook's AI research lab (Meta AI). Think of it as a specialised calculator for AI — it can process images, text, and other data through neural networks very efficiently.

Neural networks are mathematical functions with millions of adjustable numbers (called "parameters" or "weights"). During training, PyTorch automatically adjusts these numbers so the network gets better at its task — like a student learning from practice exams.

PyTorch is one of the two most popular AI frameworks (the other being TensorFlow by Google). We chose PyTorch because it's more intuitive for learning and is the standard in academic research.

Official documentation: https://pytorch.org/docs/stable/

## One image's journey through the pipeline (step by step)

1. **You upload a photo** of a skin lesion through the web interface
2. **The image is read** into the computer's memory as a grid of numbers (pixels)
3. **YOLO scans the entire image** and draws a bounding box around the most prominent object
4. **The boxed area is cropped** out as a separate smaller image (called the ROI — Region of Interest)
5. **U-Net processes the ROI** and predicts which pixels are lesion vs. background, creating a binary mask
6. **The CNN processes the same ROI** and outputs 7 probabilities (one per class)
7. **The class with the highest probability** becomes the diagnosis
8. **The risk badge** is looked up from a simple table (melanoma → High, BCC → Medium, etc.)
9. **Grad-CAM** generates a heatmap showing which parts of the image the CNN focused on
10. **Feature extraction** measures the lesion's area, shape, and colour from the mask
11. **All results are displayed** together in the web interface

## How to read the results

- **Bounding box**: The red rectangle drawn on the original image showing where YOLO found the lesion
- **Segmentation mask**: Green overlay on the ROI showing exactly which pixels U-Net identified as part of the lesion
- **Grad-CAM heatmap**: Warm colours (red/yellow) show where the CNN paid attention. Ideally, it should focus on the lesion itself
- **Circularity**: How round the lesion is (1.0 = perfect circle, 0.0 = very irregular). Irregular shapes can indicate melanoma
- **Asymmetry**: The opposite of circularity (1.0 - circularity). Higher values mean more asymmetric, which is a clinical warning sign

## What happens during training? (plain English)

- **Loss**: A number measuring how wrong the model's predictions are. Training tries to make this number as small as possible. Think of it like a score in golf — lower is better.
- **Epochs**: One complete pass through all training images. If you have 10,000 images and train for 20 epochs, the model sees each image 20 times.
- **Batch**: A group of images processed together. Instead of showing the model one image at a time (slow), we show it 16 at once (faster and more stable).
- **Learning rate (LR)**: How big of a step the model takes when adjusting its weights. Too big = overshoots the answer. Too small = takes forever to learn. Typical values: 0.001 to 0.00001.

## Transfer learning — why not train from scratch?

Training a neural network from scratch requires:
- Millions of images
- Days or weeks of training on expensive GPU hardware
- Careful architecture design

Transfer learning shortcuts this by starting with a network that has already learned useful visual patterns (edges, textures, shapes) from a large dataset like ImageNet (1.2 million images). We then only need to teach it the specific differences between our 7 skin lesion types — which requires much less data and time.

It's like hiring a professional photographer to learn dermatology. They already know how to look at images (the "backbone" knowledge), they just need to learn the medical specifics (the "head" knowledge).

## Fine-tuning vs scratch — when to choose which

| | Train from scratch | Fine-tune |
|---|---|---|
| **When to use** | You have a very large dataset, lots of compute, or need a completely custom architecture | You have limited data, limited compute, or want fast results |
| **Data needed** | Thousands to millions of images | Hundreds to thousands |
| **Training time** | Hours to days | Minutes to hours |
| **Risk** | Might underperform if data is insufficient | Might not adapt fully to unusual domains |
| **Our project** | `training/scratch/` scripts | `training/finetune/` scripts |

For this project, **fine-tuning is recommended** because HAM10000 has only ~10,000 images and we start with strong pretrained weights.

## Streamlit vs Flask — for students

- **Streamlit**: Write Python, get a web app. No HTML/CSS/JS needed. Great for data science demos and quick prototypes. Limited customisation.
- **Flask**: Full web framework. You write HTML templates, CSS, JavaScript, and Python routes. More work but complete control over the UI.

Both share the same pipeline code — zero logic duplication.

## Running the project in VS Code — step by step

1. **Open the folder** in VS Code: `File → Open Folder → select skin-lesion-detector/`
2. **Open the integrated terminal**: Press `` Ctrl+` `` (backtick)
3. **Install dependencies**:
   ```
   pip install -r requirements.txt
   ```
4. **Download pretrained models**:
   ```
   python scripts/download_models.py
   ```
5. **Run the Streamlit demo**:
   ```
   streamlit run streamlit_app.py
   ```
6. **Click the URL** that appears in the terminal (usually http://localhost:8501)

Alternatively, use the **Run panel** (Ctrl+Shift+D) and select any of the 8 preconfigured launch options.

## Common errors and how to fix them

### "Weights not found"
**Cause**: Model weights haven't been downloaded yet.
**Fix**: Run `python scripts/download_models.py`

### "No lesion detected"
**Cause**: YOLO couldn't find a prominent object in the image.
**Fix**: Try a clearer photo with:
- Good lighting (no shadows)
- Close-up framing (lesion fills most of the image)
- Sharp focus (no blur)

### Slow inference on CPU
**This is expected.** Approximate times per image:
- YOLO detection: 1-3 seconds
- U-Net segmentation: 1-2 seconds
- CNN classification: 1-2 seconds
- Total pipeline: 5-15 seconds

GPU (if available) reduces this to under 1 second.

### CUDA error
**Cause**: GPU memory issue or incompatible CUDA version.
**Fix**: The code automatically falls back to CPU. Check with:
```python
import torch
print(torch.cuda.is_available())
```

### Import error
**Cause**: Missing package.
**Fix**: `pip install -r requirements.txt`

## Your 10 learning tasks

1. **Run `01_EDA.ipynb`** — write 3 specific observations about the HAM10000 data distribution

2. **Explain in writing** why NV (melanocytic nevi) dominates the dataset and why that's a problem for training a fair classifier

3. **Run `download_models.py`** and read the full status report — what does each model need before it's ready for accurate predictions?

4. **Run `streamlit_app.py`** and test with 3 different skin images — record the diagnosis, confidence, and risk level for each

5. **Run `finetune_cnn.py`** and compare accuracy before and after fine-tuning — how much did fine-tuning improve performance?

6. **Run `evaluate.py`** on your fine-tuned CNN — find the worst-performing class. Why do you think the model struggles with this class?

7. **Explain in your own words** what the Grad-CAM heatmap is showing. Is the model looking at the right part of the image?

8. **Change the `RISK_MAP` in `config.py`** — for example, change `"bkl"` from `"Low"` to `"Medium"`. Write a 1-paragraph clinical justification for your change

9. **Add a new feature** to `features.py` (e.g., colour variance or border irregularity) and display it in `streamlit_app.py`

10. **Write a 1-page report**: "Limitations of this system for clinical use" — consider data bias, model accuracy, class imbalance, and the difference between dermoscopic and smartphone photos
