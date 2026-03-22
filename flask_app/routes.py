"""
Flask routes for the Skin Lesion Detector web application.

Endpoints:
    GET  /         — Upload page
    POST /analyse  — Process uploaded image and show results
    GET  /health   — Health check endpoint
    GET  /download_report — Download JSON analysis report
"""

import json

import cv2
import numpy as np
from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
    Response,
)

from config import DEVICE, FLASK_ALLOWED_EXTS, CLASS_LABELS
from utils.visualisation import encode_image_base64

bp = Blueprint("main", __name__)


@bp.route("/", methods=["GET"])
def index():
    """Render the upload page."""
    return render_template("index.html")


@bp.route("/analyse", methods=["POST"])
def analyse():
    """Process an uploaded skin image through the pipeline."""
    if current_app.pipeline is None:
        flash("Models not loaded. Run: python scripts/download_models.py")
        return redirect(url_for("main.index"))

    file = request.files.get("image")

    # Validate file
    if not file or file.filename == "":
        flash("No file selected. Please choose an image.")
        return redirect(url_for("main.index")), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in FLASK_ALLOWED_EXTS:
        flash(f"Invalid file type '.{ext}'. Allowed: {', '.join(FLASK_ALLOWED_EXTS)}")
        return redirect(url_for("main.index")), 400

    file_bytes = file.read()
    if len(file_bytes) == 0:
        flash("Uploaded file is empty.")
        return redirect(url_for("main.index")), 400

    # Decode image
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image_bgr is None:
        flash("Could not decode image. Please try a different file.")
        return redirect(url_for("main.index")), 400

    # Run pipeline
    result = current_app.pipeline.run(image_bgr)

    # Build context — convert numpy images to base64 strings
    ctx = {
        "status": result["status"],
        "message": result["message"],
    }

    # Annotated image is always available
    ctx["annotated_b64"] = encode_image_base64(result["annotated_img"])

    if result["status"] == "success":
        ctx["roi_b64"] = encode_image_base64(result["roi"])
        ctx["mask_b64"] = encode_image_base64(result["mask_overlay"])
        ctx["heatmap_b64"] = encode_image_base64(result["heatmap"])
        ctx["class_code"] = result["class_code"]
        ctx["class_label"] = result["class_label"]
        ctx["class_description"] = result["class_description"]
        ctx["confidence"] = result["confidence"]
        ctx["confidence_pct"] = f"{result['confidence']:.1%}"
        ctx["risk_level"] = result["risk_level"]
        ctx["risk_colour"] = result["risk_colour"]
        ctx["yolo_confidence"] = result["yolo_confidence"]
        ctx["yolo_confidence_pct"] = f"{result['yolo_confidence']:.1%}"
        ctx["bounding_box"] = list(result["bounding_box"])
        ctx["features"] = result["features"]

        # All probabilities with full labels
        ctx["all_probs"] = {
            code: {
                "label": CLASS_LABELS[code],
                "prob": prob,
                "pct": f"{prob:.1%}",
                "bar_width": f"{prob * 100:.1f}",
            }
            for code, prob in result["all_probs"].items()
        }

        # Colour swatch values
        ctx["mean_r"] = int(result["features"]["mean_r"] * 255)
        ctx["mean_g"] = int(result["features"]["mean_g"] * 255)
        ctx["mean_b"] = int(result["features"]["mean_b"] * 255)

        # Store report in session for download
        report = {
            "diagnosis": {
                "class_code": result["class_code"],
                "class_label": result["class_label"],
                "confidence": result["confidence"],
                "all_probabilities": result["all_probs"],
            },
            "risk": {"level": result["risk_level"]},
            "detection": {
                "bounding_box": list(result["bounding_box"]),
                "yolo_confidence": result["yolo_confidence"],
            },
            "features": result["features"],
        }
        session["last_report"] = json.dumps(report, indent=2)

    return render_template("result.html", ctx=ctx)


@bp.route("/download_report", methods=["GET"])
def download_report():
    """Download the last analysis report as JSON."""
    report_json = session.get("last_report")
    if not report_json:
        flash("No report available. Analyse an image first.")
        return redirect(url_for("main.index"))

    return Response(
        report_json,
        mimetype="application/json",
        headers={"Content-Disposition": "attachment;filename=lesion_report.json"},
    )


@bp.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "pipeline_loaded": current_app.pipeline is not None,
    })


@bp.errorhandler(413)
def file_too_large(e):
    """Handle file size exceeded error."""
    flash("File too large (max 16MB)")
    return redirect(url_for("main.index"))


@bp.errorhandler(500)
def internal_error(e):
    """Handle internal server errors."""
    flash("Internal error")
    return redirect(url_for("main.index"))
