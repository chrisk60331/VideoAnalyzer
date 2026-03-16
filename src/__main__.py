"""Allow running with `python -m src`."""

from src.app import app
import os

host = os.environ.get("FLASK_HOST", "0.0.0.0")
port = int(os.environ.get("FLASK_PORT", "5050"))
debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
app.run(host=host, port=port, debug=debug)
