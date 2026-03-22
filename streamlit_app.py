"""
Streamlit UI for the Skin Lesion Detector.

Primary demo entry point. Run from VS Code terminal:
    streamlit run streamlit_app.py

Opens at http://localhost:8501 in any browser.
"""

import json

import cv2
import numpy as np
import streamlit as st

from config import (
    CLASS_LABELS,
    RISK_COLOURS,
    UNET_WEIGHTS,
    UNET_FINETUNED,
    CNN_WEIGHTS,
    CNN_FINETUNED,
)
from pipeline import SkinLesionPipeline

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Lesion Detector",
    layout="wide",
    page_icon="\U0001f52c",
    initial_sidebar_state="expanded",
)


# ── Load pipeline (cached across reruns) ──────────────────────────────────
@st.cache_resource
def load_pipeline():
    """Load the analysis pipeline. Cached so models load only once."""
    with st.spinner("Loading AI models — first run may take 30 seconds..."):
        return SkinLesionPipeline(use_finetuned=True)


pipeline = None
try:
    pipeline = load_pipeline()
except Exception as e:
    st.warning(
        f"Pipeline failed to load: {e}\n\n"
        "Run these commands to fix:\n"
        "```\npython scripts/download_models.py\n```"
    )

# ── Sidebar ───────────────────────────────────────────────────────────────
st.sidebar.title("\u2699\ufe0f Settings")

st.sidebar.subheader("Model Status")
if UNET_WEIGHTS.exists():
    st.sidebar.success("U-Net pretrained \u2713")
else:
    st.sidebar.error("U-Net \u2717 — run: python scripts/download_models.py")

if UNET_FINETUNED.exists():
    st.sidebar.info("U-Net finetuned \u2713")
else:
    st.sidebar.caption("U-Net not yet fine-tuned")

if CNN_WEIGHTS.exists():
    st.sidebar.success("CNN pretrained \u2713")
else:
    st.sidebar.error("CNN \u2717 — run: python scripts/download_models.py")

if CNN_FINETUNED.exists():
    st.sidebar.info("CNN finetuned \u2713")
else:
    st.sidebar.caption("CNN not yet fine-tuned (run finetune_cnn.py)")

st.sidebar.info("YOLO: auto-downloaded on first run")

st.sidebar.subheader("Detection Settings")
conf_threshold = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
)

st.sidebar.subheader("About")
st.sidebar.write(
    "AI-assisted skin lesion analysis using YOLO detection, "
    "U-Net segmentation, and CNN classification. "
    "Built for educational use with PyTorch."
)

st.sidebar.warning(
    "This tool is for EDUCATIONAL USE ONLY. "
    "It is NOT a medical diagnostic tool. "
    "Always consult a qualified dermatologist."
)

# ── Main ──────────────────────────────────────────────────────────────────
st.title("\U0001f52c Skin Lesion Detector")
st.caption("Upload a dermoscopic skin image for AI-assisted lesion analysis.")

tab_upload, tab_cam = st.tabs(["\U0001f4c1 Upload Image", "\U0001f4f7 Webcam Capture"])

active_image_bytes = None

with tab_upload:
    uploaded = st.file_uploader("Choose image", type=["jpg", "jpeg", "png"])
    if uploaded:
        st.image(uploaded, caption="Uploaded image", use_container_width=True)
        active_image_bytes = uploaded.getvalue()

with tab_cam:
    camera_photo = st.camera_input("Capture skin lesion")
    if camera_photo:
        active_image_bytes = camera_photo.getvalue()

# ── Analysis ──────────────────────────────────────────────────────────────
if active_image_bytes:
    if st.button("Analyse", type="primary"):
        if pipeline is None:
            st.error(
                "Models not loaded. Run:\n"
                "```\npython scripts/download_models.py\n```"
            )
        else:
            # Decode image bytes to numpy BGR
            file_bytes = np.frombuffer(active_image_bytes, dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if image_bgr is None:
                st.error("Could not decode image. Please try a different file.")
            else:
                with st.spinner("Analysing — please wait..."):
                    result = pipeline.run(image_bgr)

                # ── Results ───────────────────────────────────────────
                status = result["status"]

                if status == "no_lesion":
                    st.warning(result["message"])
                    st.info(
                        "Tips for better results:\n"
                        "- Use a clear, well-lit close-up photo\n"
                        "- Centre the lesion in the frame\n"
                        "- Avoid shadows and reflections"
                    )
                elif status == "empty_mask":
                    st.warning(result["message"])
                elif status == "invalid_roi":
                    st.warning(result["message"])
                elif status == "success":
                    st.divider()
                    st.subheader("\U0001f4ca Analysis Results")

                    # Row 1 — 4 image columns
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.image(
                            result["annotated_img"],
                            caption="Detection",
                            use_container_width=True,
                        )
                    with col2:
                        st.image(
                            result["roi"],
                            caption="Region of interest",
                            use_container_width=True,
                        )
                    with col3:
                        st.image(
                            result["mask_overlay"],
                            caption="Segmentation mask",
                            use_container_width=True,
                        )
                    with col4:
                        st.image(
                            result["heatmap"],
                            caption="AI attention (Grad-CAM)",
                            use_container_width=True,
                        )

                    st.divider()

                    # PRIMARY DIAGNOSIS
                    class_label = result["class_label"]
                    class_description = result["class_description"]
                    confidence = result["confidence"]
                    all_probs = result["all_probs"]
                    risk_level = result["risk_level"]
                    risk_colour = result["risk_colour"]

                    st.subheader(f"\U0001f52c Diagnosis: {class_label}")
                    st.caption(class_description)
                    st.progress(confidence, text=f"Confidence: {confidence:.1%}")

                    st.markdown("**All class probabilities:**")
                    display_probs = {
                        CLASS_LABELS[k]: v for k, v in all_probs.items()
                    }
                    st.bar_chart(display_probs)

                    # SECONDARY RISK BADGE
                    st.markdown(
                        f"**Derived Risk Level:** :{risk_colour}[**{risk_level} RISK**]"
                    )
                    st.caption(
                        "Risk derived from diagnosis class. Not a medical assessment."
                    )

                    st.divider()

                    # Metrics
                    features = result["features"]
                    yolo_confidence = result["yolo_confidence"]

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Diagnosis confidence", f"{confidence:.1%}")
                    m2.metric("YOLO confidence", f"{yolo_confidence:.1%}")
                    m3.metric("Lesion area", f"{features['lesion_area']:,} px")
                    m4.metric("Circularity", f"{features['circularity']:.3f}")
                    m5.metric("Asymmetry", f"{features['asymmetry']:.3f}")

                    # Mean colour swatch
                    r = int(features["mean_r"] * 255)
                    g = int(features["mean_g"] * 255)
                    b = int(features["mean_b"] * 255)
                    st.markdown(
                        f'<div style="width:60px;height:24px;background:rgb({r},{g},{b});'
                        f'border-radius:4px;border:1px solid #ccc;"></div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Mean lesion colour — R:{r} G:{g} B:{b}")

                    # Download JSON report
                    bounding_box = result["bounding_box"]
                    report = {
                        "diagnosis": {
                            "class_code": result["class_code"],
                            "class_label": class_label,
                            "confidence": confidence,
                            "all_probabilities": all_probs,
                        },
                        "risk": {"level": risk_level},
                        "detection": {
                            "bounding_box": list(bounding_box),
                            "yolo_confidence": yolo_confidence,
                        },
                        "features": features,
                    }
                    st.download_button(
                        "\u2b07\ufe0f Download Report (JSON)",
                        json.dumps(report, indent=2),
                        "lesion_report.json",
                        "application/json",
                    )
