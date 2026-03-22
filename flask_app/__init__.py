"""
Flask application factory for the Skin Lesion Detector.

Usage:
    from flask_app import create_app
    app = create_app()
"""

from flask import Flask

from config import FLASK_SECRET_KEY, FLASK_MAX_UPLOAD_MB, FLASK_UPLOAD_FOLDER
from pipeline import SkinLesionPipeline


def create_app() -> Flask:
    """Create and configure the Flask application.

    Returns:
        Configured Flask app with pipeline attached.
    """
    app = Flask(__name__)
    app.secret_key = FLASK_SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = FLASK_MAX_UPLOAD_MB * 1024 * 1024

    FLASK_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

    try:
        app.pipeline = SkinLesionPipeline(use_finetuned=True)
    except Exception as e:
        app.pipeline = None
        print(f"WARNING: Pipeline failed to load: {e}")
        print("Run: python scripts/download_models.py")

    from flask_app.routes import bp
    app.register_blueprint(bp)

    return app


__all__ = ["create_app"]
