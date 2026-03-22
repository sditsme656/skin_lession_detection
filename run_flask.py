"""
Flask server entry point for the Skin Lesion Detector.

Usage:
    python run_flask.py

Opens at http://localhost:5000
"""

from flask_app import create_app

app = create_app()

if __name__ == "__main__":
    print("=" * 50)
    print("  Skin Lesion Detector — Flask Server")
    print("=" * 50)
    print("Open http://localhost:5000 in your browser")
    print("Health check: http://localhost:5000/health")
    print("Press Ctrl+C to stop")
    print("=" * 50)
    # debug=False — pipeline loaded once in create_app()
    # debug=True causes double-loading which wastes memory
    app.run(host="0.0.0.0", port=5000, debug=False)
