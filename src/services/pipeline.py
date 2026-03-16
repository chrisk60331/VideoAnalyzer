"""Video processing pipeline — orchestrates all analysis steps."""

import json
import logging
import subprocess
from pathlib import Path

from src.models import Video, VideoAnalysis, Scene, AudioSegment

_log = logging.getLogger(__name__)

TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"


def process_video(video: Video) -> VideoAnalysis:
    """Run the full analysis pipeline on an uploaded video."""
    video_id = video.video_id
    out_dir = TMP_DIR / video_id

    _log.info("[%s] Starting pipeline", video_id)

    # Step 1: Probe video metadata
    meta = _probe_video(video_id)
    duration = meta["duration"]
    resolution = meta["resolution"]
    fps = meta["fps"]
    _log.info("[%s] Probed: %.1fs, %s, %.1f fps", video_id, duration, resolution, fps)

    # Step 2: Extract audio (may be None for videos without audio)
    from src.services.transcriber import extract_audio
    audio_path = extract_audio(video_id)
    has_audio = audio_path is not None
    _log.info("[%s] Audio: %s", video_id, "extracted" if has_audio else "no audio stream")

    # Step 3: Transcribe
    from src.services.transcriber import transcribe_video
    vtt_text = transcribe_video(video_id)
    _log.info("[%s] Transcript generated (%d chars)", video_id, len(vtt_text))

    # Step 4: Extract frames at 1 FPS
    frames_dir = _extract_frames(video_id)
    _log.info("[%s] Frames extracted to %s", video_id, frames_dir)

    # Step 5: YOLO detection
    from src.services.detector import detect_frames, build_object_timeline
    frame_detections = detect_frames(frames_dir)
    object_timeline = build_object_timeline(frame_detections)
    _log.info("[%s] Detected %d unique objects", video_id, len(object_timeline))

    # Step 6: Visual analysis
    from src.services.visual import analyze_frames, detect_scene_cuts, build_scenes
    visual_data = analyze_frames(frames_dir)
    scene_cuts = detect_scene_cuts(visual_data)
    scene_dicts = build_scenes(visual_data, scene_cuts, duration)
    _log.info("[%s] Found %d scene cuts, %d scenes", video_id, len(scene_cuts), len(scene_dicts))

    # Step 7: Audio analysis
    from src.services.audio import analyze_audio
    audio_segments = analyze_audio(video_id)
    _log.info("[%s] Audio: %d segments", video_id, len(audio_segments))

    # Step 8: Enrich scenes with objects, speech, and audio info
    scenes = _enrich_scenes(scene_dicts, frame_detections, audio_segments)

    # Step 9: OCR on scene-cut keyframes
    keyframe_ts = [0.0] + scene_cuts
    try:
        from src.services.ocr import extract_text_from_frames
        ocr_results = extract_text_from_frames(frames_dir, keyframe_ts)
        for scene in scenes:
            for ts, texts in ocr_results.items():
                if scene.start_sec <= ts < scene.end_sec:
                    scene.ocr_text.extend(texts)
        _log.info("[%s] OCR: text found in %d keyframes", video_id, len(ocr_results))
    except Exception as e:
        _log.warning("[%s] OCR skipped: %s", video_id, e)

    # Step 10: Assemble
    analysis = VideoAnalysis(
        video_id=video_id,
        filename=video.filename,
        duration_sec=duration,
        resolution=resolution,
        fps=fps,
        scenes=scenes,
        object_timeline=object_timeline,
        frame_detections=frame_detections,
        audio_segments=audio_segments,
        vtt_transcript=vtt_text,
    )
    analysis.context_document = _build_context_document(analysis)

    # Save analysis to disk
    analysis_path = out_dir / "analysis.json"
    analysis_path.write_text(analysis.model_dump_json(indent=2))
    _log.info("[%s] Pipeline complete", video_id)

    return analysis


def _probe_video(video_id: str) -> dict:
    """Use ffprobe to get video metadata."""
    from src.services.transcriber import _find_video
    video_path = _find_video(video_id)

    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    info = json.loads(result.stdout)

    duration = float(info.get("format", {}).get("duration", 0))
    width = height = 0
    fps = 0.0

    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            width = stream.get("width", 0)
            height = stream.get("height", 0)
            r_frame_rate = stream.get("r_frame_rate", "0/1")
            try:
                num, den = r_frame_rate.split("/")
                fps = float(num) / float(den) if float(den) else 0
            except (ValueError, ZeroDivisionError):
                fps = 0
            break

    return {
        "duration": duration,
        "resolution": f"{width}x{height}",
        "fps": round(fps, 1),
    }


def _extract_frames(video_id: str) -> Path:
    """Extract frames at 1 FPS using ffmpeg."""
    from src.services.transcriber import _find_video
    video_path = _find_video(video_id)
    frames_dir = TMP_DIR / video_id / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    if list(frames_dir.glob("frame_*.jpg")):
        return frames_dir

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", "fps=1",
            "-q:v", "2",
            str(frames_dir / "frame_%05d.jpg"),
        ],
        capture_output=True,
        timeout=600,
    )

    return frames_dir


def _enrich_scenes(
    scene_dicts: list[dict],
    frame_detections: list,
    audio_segments: list[AudioSegment],
) -> list[Scene]:
    """Add object and audio info to scene descriptors."""
    scenes = []
    for sd in scene_dicts:
        objects_in_scene: set[str] = set()
        for det in frame_detections:
            if sd["start_sec"] <= det.timestamp < sd["end_sec"]:
                objects_in_scene.update(det.labels)

        has_speech = False
        has_music = False
        for seg in audio_segments:
            if seg.end_sec <= sd["start_sec"] or seg.start_sec >= sd["end_sec"]:
                continue
            if seg.type == "speech":
                has_speech = True
            elif seg.type == "music/noise":
                has_music = True

        scenes.append(Scene(
            index=sd["index"],
            start_sec=sd["start_sec"],
            end_sec=sd["end_sec"],
            dominant_colors=sd.get("dominant_colors", []),
            avg_brightness=sd.get("avg_brightness", 128.0),
            avg_motion=sd.get("avg_motion", 0.0),
            objects=sorted(objects_in_scene),
            has_speech=has_speech,
            has_music=has_music,
        ))

    return scenes


def _format_time(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m}:{s:02d}"


def _build_context_document(analysis: VideoAnalysis) -> str:
    """Build a structured text document for the assistant's context."""
    lines = [
        f"Video: {analysis.filename} ({_format_time(analysis.duration_sec)}, "
        f"{analysis.resolution}, {analysis.fps} fps)",
        "",
        "## Scenes",
    ]

    for scene in analysis.scenes:
        palette = ", ".join(scene.dominant_colors[:3]) if scene.dominant_colors else "n/a"
        objs = ", ".join(scene.objects) if scene.objects else "none"
        audio_tags = []
        if scene.has_speech:
            audio_tags.append("speech")
        if scene.has_music:
            audio_tags.append("music/noise")
        audio_str = " + ".join(audio_tags) if audio_tags else "quiet"
        motion_desc = "high" if scene.avg_motion > 0.08 else "medium" if scene.avg_motion > 0.03 else "low"
        bright_desc = "bright" if scene.avg_brightness > 170 else "dark" if scene.avg_brightness < 85 else "normal"
        ocr_str = f' | text on screen: "{"; ".join(scene.ocr_text)}"' if scene.ocr_text else ""

        lines.append(
            f"  {_format_time(scene.start_sec)}-{_format_time(scene.end_sec)}: "
            f"[{bright_desc}, {motion_desc} motion] colors({palette}) | "
            f"objects({objs}) | audio({audio_str}){ocr_str}"
        )

    lines.append("")
    lines.append("## Object Timeline")
    for obj in analysis.object_timeline:
        lines.append(
            f"  {obj.label}: {_format_time(obj.first_seen)}-{_format_time(obj.last_seen)} "
            f"({obj.frame_count} frames, peak {obj.peak_confidence:.0%})"
        )

    lines.append("")
    lines.append("## Audio Segments")
    for seg in analysis.audio_segments:
        lines.append(f"  {_format_time(seg.start_sec)}-{_format_time(seg.end_sec)}: {seg.type}")

    lines.append("")
    lines.append("## Transcript (VTT)")
    vtt_preview = analysis.vtt_transcript[:4000]
    if len(analysis.vtt_transcript) > 4000:
        vtt_preview += "\n... (truncated, use get_transcript tool for full text)"
    lines.append(vtt_preview)

    return "\n".join(lines)
