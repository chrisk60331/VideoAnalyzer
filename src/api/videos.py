"""Video upload, status, serve, and enrichment endpoints."""

import logging
import threading
from pathlib import Path

from flask import Blueprint, request, jsonify, send_file, current_app

from src.models import Video

_log = logging.getLogger(__name__)

videos_bp = Blueprint("videos", __name__, url_prefix="/api/videos")

TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
MAX_SIZE = 500 * 1024 * 1024  # 500MB


@videos_bp.route("", methods=["POST"])
def upload_video():
    """Upload a video file and start processing."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported format: {ext}"}), 400

    video = Video(filename=file.filename)
    out_dir = TMP_DIR / video.video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    save_path = out_dir / f"source{ext}"
    file.save(str(save_path))
    _log.info("Uploaded %s as %s (%s)", file.filename, video.video_id, save_path)

    from src.services.video_service import create_video, save_local
    video.status = "processing"
    video = create_video(video)
    save_local(video)

    app = current_app._get_current_object()
    t = threading.Thread(target=_run_pipeline, args=(app, video), daemon=True)
    t.start()

    return jsonify({
        "video_id": video.video_id,
        "thread_id": video.thread_id,
        "status": video.status,
    }), 202


def _run_pipeline(app, video: Video):
    """Run the processing pipeline in a background thread."""
    with app.app_context():
        from src.services.pipeline import process_video
        from src.services.video_service import update_video, save_local

        try:
            analysis = process_video(video)
            video.analysis = analysis
            video.status = "ready"
        except Exception as e:
            _log.exception("Pipeline failed for %s", video.video_id)
            video.status = "error"
            video.error_message = str(e)

        save_local(video)
        try:
            update_video(video)
        except Exception:
            _log.warning("Failed to update Backboard for %s", video.video_id, exc_info=True)


@videos_bp.route("", methods=["GET"])
def list_videos():
    """List all videos."""
    from src.services.video_service import list_videos as _list
    try:
        videos = _list()
    except Exception:
        videos = _list_local()

    return jsonify([
        {
            "video_id": v.video_id,
            "filename": v.filename,
            "status": v.status,
            "thread_id": v.thread_id,
            "created_at": v.created_at,
            "duration": v.analysis.duration_sec if v.analysis else None,
            "error": v.error_message,
        }
        for v in videos
    ])


@videos_bp.route("/<video_id>", methods=["GET"])
def get_video(video_id: str):
    """Get video details and analysis."""
    from src.services.video_service import get_video as _get
    video = _get(video_id)
    if not video:
        return jsonify({"error": "Video not found"}), 404

    data = {
        "video_id": video.video_id,
        "filename": video.filename,
        "status": video.status,
        "thread_id": video.thread_id,
        "created_at": video.created_at,
        "error": video.error_message,
    }
    if video.analysis:
        data["analysis"] = {
            "duration_sec": video.analysis.duration_sec,
            "resolution": video.analysis.resolution,
            "fps": video.analysis.fps,
            "scenes": [s.model_dump() for s in video.analysis.scenes],
            "object_timeline": [o.model_dump() for o in video.analysis.object_timeline],
            "audio_segments": [a.model_dump() for a in video.analysis.audio_segments],
            "context_document": video.analysis.context_document,
        }
    return jsonify(data)


@videos_bp.route("/<video_id>/video", methods=["GET"])
def serve_video(video_id: str):
    """Serve the source video file."""
    out_dir = TMP_DIR / video_id
    for ext in (".mp4", ".mov", ".webm", ".avi", ".mkv"):
        p = out_dir / f"source{ext}"
        if p.exists():
            return send_file(str(p))
    return jsonify({"error": "Video file not found"}), 404


@videos_bp.route("/<video_id>/transcript.vtt", methods=["GET"])
def serve_vtt(video_id: str):
    """Serve the VTT transcript file."""
    vtt_path = TMP_DIR / video_id / "transcript.vtt"
    if not vtt_path.exists():
        return jsonify({"error": "No transcript"}), 404
    return send_file(str(vtt_path), mimetype="text/vtt")


def _list_local() -> list[Video]:
    """Fallback: list videos from local tmp directory."""
    videos = []
    if not TMP_DIR.exists():
        return videos
    for d in TMP_DIR.iterdir():
        if d.is_dir():
            meta_path = d / "video.json"
            if meta_path.exists():
                try:
                    videos.append(Video.model_validate_json(meta_path.read_text()))
                except Exception:
                    continue
    return sorted(videos, key=lambda v: v.created_at, reverse=True)
