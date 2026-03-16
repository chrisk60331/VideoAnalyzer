"""Flask application entry point."""

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, jsonify

load_dotenv()


def create_app() -> Flask:
    base_dir = Path(__file__).resolve().parent.parent
    template_dir = base_dir / "templates"

    app = Flask(__name__, template_folder=str(template_dir))

    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", os.urandom(32))
    app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500MB

    from src.api.videos import videos_bp
    from src.api.chat import chat_bp

    app.register_blueprint(videos_bp)
    app.register_blueprint(chat_bp)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/video/<video_id>")
    def workspace(video_id):
        return render_template("workspace.html", video_id=video_id)

    @app.route("/health")
    def health():
        return jsonify({"status": "healthy"})

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", "5050"))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host=host, port=port, debug=debug)
