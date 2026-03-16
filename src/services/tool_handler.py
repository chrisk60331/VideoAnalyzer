"""Route assistant tool calls to the appropriate service functions."""

import json
import logging
import re
import traceback
from pathlib import Path

from src.models import ToolResult

_log = logging.getLogger(__name__)

TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"


def handle_tool_call(function_name: str, arguments: dict) -> str:
    """Execute a tool call and return the JSON-serialized result string."""
    handler = _HANDLERS.get(function_name)
    if not handler:
        result = ToolResult(success=False, message=f"Unknown tool: {function_name}")
        return result.model_dump_json()

    try:
        result = handler(arguments)
        return result.model_dump_json()
    except Exception as exc:
        traceback.print_exc()
        result = ToolResult(success=False, message=str(exc))
        return result.model_dump_json()


def _load_analysis(video_id: str) -> dict | None:
    analysis_path = TMP_DIR / video_id / "analysis.json"
    if not analysis_path.exists():
        return None
    try:
        return json.loads(analysis_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _parse_time_str(ts: str) -> float:
    """Parse MM:SS or HH:MM:SS to seconds."""
    parts = ts.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def _handle_get_transcript(args: dict) -> ToolResult:
    from src.services.transcriber import get_transcript

    video_id = args["video_id"]
    vtt_text = get_transcript(video_id)
    if not vtt_text:
        return ToolResult(success=False, message="No transcript available")

    start = args.get("start_time")
    end = args.get("end_time")
    if start or end:
        vtt_text = _filter_vtt(vtt_text, start, end)

    preview = vtt_text[:5000]
    truncated = len(vtt_text) > 5000
    lines = [l.strip() for l in vtt_text.split("\n") if l.strip() and "-->" not in l and l.strip() != "WEBVTT"]
    text_summary = " ".join(lines[:10])
    return ToolResult(
        message=f"Transcript ({len(lines)} cues): \"{text_summary[:300]}\"" + ("..." if truncated else ""),
        data={"transcript": preview, "full_length": len(vtt_text)},
    )


def _filter_vtt(vtt_text: str, start_str: str | None, end_str: str | None) -> str:
    """Filter VTT cues to a time range."""
    start_sec = _parse_time_str(start_str) if start_str else 0
    end_sec = _parse_time_str(end_str) if end_str else 999999

    lines = vtt_text.split("\n")
    out = ["WEBVTT", ""]
    ts_pat = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})")
    i = 0

    while i < len(lines):
        m = ts_pat.match(lines[i])
        if m:
            cue_start = _parse_vtt_time(m.group(1))
            cue_end = _parse_vtt_time(m.group(2))
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_lines.append(lines[i])
                i += 1
            if cue_end > start_sec and cue_start < end_sec:
                out.append(m.group(0))
                out.extend(text_lines)
                out.append("")
        i += 1

    return "\n".join(out)


def _parse_vtt_time(s: str) -> float:
    parts = s.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return 0


def _handle_get_objects_at_time(args: dict) -> ToolResult:
    video_id = args["video_id"]
    ts = _parse_time_str(args["timestamp"])
    analysis = _load_analysis(video_id)
    if not analysis:
        return ToolResult(success=False, message="No analysis available")

    frame_sec = int(ts)
    closest = None
    for det in analysis.get("frame_detections", []):
        if abs(det["timestamp"] - frame_sec) <= 1:
            closest = det
            break

    if not closest:
        for det in analysis.get("frame_detections", []):
            if closest is None or abs(det["timestamp"] - ts) < abs(closest["timestamp"] - ts):
                closest = det

    if not closest:
        return ToolResult(message="No detections found near that timestamp")

    objects = [
        {"label": l, "confidence": c}
        for l, c in zip(closest["labels"], closest["confidences"])
    ]
    obj_desc = ", ".join(
        f"{o['label']} ({o['confidence']:.0%})" for o in objects
    ) if objects else "none"
    return ToolResult(
        message=f"At {args['timestamp']}, detected: {obj_desc}",
        data={"timestamp": closest["timestamp"], "objects": objects},
    )


def _handle_get_scene_info(args: dict) -> ToolResult:
    video_id = args["video_id"]
    scene_idx = args["scene_index"]
    analysis = _load_analysis(video_id)
    if not analysis:
        return ToolResult(success=False, message="No analysis available")

    scenes = analysis.get("scenes", [])
    if scene_idx < 0 or scene_idx >= len(scenes):
        return ToolResult(success=False, message=f"Scene index {scene_idx} out of range (0-{len(scenes)-1})")

    scene = scenes[scene_idx]
    s = scene
    colors = ", ".join(s.get("dominant_colors", [])[:3]) or "n/a"
    objs = ", ".join(s.get("objects", [])) or "none"
    audio_parts = []
    if s.get("has_speech"):
        audio_parts.append("speech")
    if s.get("has_music"):
        audio_parts.append("music/noise")
    audio = " + ".join(audio_parts) or "quiet"
    ocr = "; ".join(s.get("ocr_text", [])) or ""
    ocr_str = f' | on-screen text: "{ocr}"' if ocr else ""

    return ToolResult(
        message=(
            f"Scene {scene_idx} ({s.get('start_sec',0):.0f}s-{s.get('end_sec',0):.0f}s): "
            f"colors({colors}), objects({objs}), audio({audio}){ocr_str}"
        ),
        data=scene,
    )


def _handle_get_object_timeline(args: dict) -> ToolResult:
    video_id = args["video_id"]
    label = args["object_label"].lower()
    analysis = _load_analysis(video_id)
    if not analysis:
        return ToolResult(success=False, message="No analysis available")

    matches = [
        o for o in analysis.get("object_timeline", [])
        if o["label"].lower() == label
    ]

    if not matches:
        all_labels = [o["label"] for o in analysis.get("object_timeline", [])]
        return ToolResult(
            success=False,
            message=f"'{label}' not found. Available objects: {', '.join(all_labels)}",
        )

    span_descs = [
        f"{m['first_seen']:.0f}s-{m['last_seen']:.0f}s ({m['frame_count']} frames, peak {m['peak_confidence']:.0%})"
        for m in matches
    ]
    return ToolResult(
        message=f"'{label}' appears: {'; '.join(span_descs)}",
        data={"spans": matches},
    )


def _handle_get_audio_segments(args: dict) -> ToolResult:
    video_id = args["video_id"]
    analysis = _load_analysis(video_id)
    if not analysis:
        return ToolResult(success=False, message="No analysis available")

    segments = analysis.get("audio_segments", [])
    seg_descs = [
        f"{s['start_sec']:.0f}s-{s['end_sec']:.0f}s: {s['type']}"
        for s in segments[:15]
    ]
    summary = "; ".join(seg_descs)
    if len(segments) > 15:
        summary += f" ... and {len(segments)-15} more"
    return ToolResult(
        message=f"Audio timeline: {summary}" if seg_descs else "No audio segments found",
        data={"segments": segments},
    )


def _handle_search_transcript(args: dict) -> ToolResult:
    from src.services.transcriber import get_transcript

    video_id = args["video_id"]
    query = args["query"].lower()
    vtt_text = get_transcript(video_id)
    if not vtt_text:
        return ToolResult(success=False, message="No transcript available")

    lines = vtt_text.split("\n")
    ts_pat = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})")
    matches = []
    i = 0

    while i < len(lines):
        m = ts_pat.match(lines[i])
        if m:
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_lines.append(lines[i].strip())
                i += 1
            text = " ".join(text_lines)
            if query in text.lower():
                matches.append({"time": m.group(1), "text": text})
        i += 1

    if not matches:
        return ToolResult(message=f"No matches found for '{query}'")

    return ToolResult(
        message=f"Found {len(matches)} match(es) for '{query}'",
        data={"matches": matches[:20]},
    )


_HANDLERS = {
    "get_transcript": _handle_get_transcript,
    "get_objects_at_time": _handle_get_objects_at_time,
    "get_scene_info": _handle_get_scene_info,
    "get_object_timeline": _handle_get_object_timeline,
    "get_audio_segments": _handle_get_audio_segments,
    "search_transcript": _handle_search_transcript,
}
