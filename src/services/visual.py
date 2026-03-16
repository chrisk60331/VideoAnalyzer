"""Visual analysis — color palette, brightness, motion intensity, scene cut detection."""

import logging
from pathlib import Path

import numpy as np
from PIL import Image

_log = logging.getLogger(__name__)


def analyze_frames(frames_dir: Path) -> dict:
    """Analyze all frames for color, brightness, and motion. Returns raw per-frame data."""
    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_files:
        return {"colors": [], "brightness": [], "motion": [], "timestamps": []}

    prev_gray = None
    colors_list = []
    brightness_list = []
    motion_list = []
    timestamps = []

    for frame_file in frame_files:
        ts = _parse_timestamp(frame_file.stem)
        timestamps.append(ts)

        img = Image.open(frame_file).convert("RGB")

        colors_list.append(_dominant_colors(img, n=3))
        brightness_list.append(_brightness(img))

        gray = np.array(img.convert("L"), dtype=np.float32)
        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = np.mean(np.abs(gray - prev_gray)) / 255.0
            motion_list.append(round(float(diff), 4))
        else:
            motion_list.append(0.0)
        prev_gray = gray

    return {
        "colors": colors_list,
        "brightness": brightness_list,
        "motion": motion_list,
        "timestamps": timestamps,
    }


def detect_scene_cuts(visual_data: dict, motion_threshold: float = 0.15) -> list[float]:
    """Detect scene cuts based on motion intensity spikes. Returns cut timestamps."""
    motion = visual_data["motion"]
    timestamps = visual_data["timestamps"]
    if not motion:
        return []

    mean_motion = np.mean(motion) if motion else 0
    threshold = max(motion_threshold, mean_motion * 3)

    cuts = []
    for i, m in enumerate(motion):
        if m > threshold:
            cuts.append(timestamps[i])

    return cuts


def build_scenes(visual_data: dict, scene_cuts: list[float], duration: float) -> list[dict]:
    """Build scene descriptors from visual data and cut points."""
    timestamps = visual_data["timestamps"]
    if not timestamps:
        return []

    boundaries = [0.0] + sorted(scene_cuts) + [duration]

    scenes = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        if end - start < 0.5:
            continue

        frame_indices = [
            j for j, ts in enumerate(timestamps)
            if start <= ts < end
        ]

        if not frame_indices:
            scenes.append({
                "index": len(scenes),
                "start_sec": round(start, 1),
                "end_sec": round(end, 1),
                "dominant_colors": [],
                "avg_brightness": 128.0,
                "avg_motion": 0.0,
            })
            continue

        all_colors: list[str] = []
        for j in frame_indices:
            all_colors.extend(visual_data["colors"][j])
        unique_colors = list(dict.fromkeys(all_colors))[:5]

        avg_bright = round(np.mean([visual_data["brightness"][j] for j in frame_indices]), 1)
        avg_mot = round(float(np.mean([visual_data["motion"][j] for j in frame_indices])), 4)

        scenes.append({
            "index": len(scenes),
            "start_sec": round(start, 1),
            "end_sec": round(end, 1),
            "dominant_colors": unique_colors,
            "avg_brightness": avg_bright,
            "avg_motion": avg_mot,
        })

    return scenes


def _dominant_colors(img: Image.Image, n: int = 3) -> list[str]:
    """Extract dominant colors by downscaling and picking most common."""
    small = img.resize((8, 8), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())

    from collections import Counter
    counts = Counter(pixels)
    top = counts.most_common(n)
    return [f"#{r:02x}{g:02x}{b:02x}" for (r, g, b), _ in top]


def _brightness(img: Image.Image) -> float:
    """Average brightness (0-255) of the image."""
    gray = np.array(img.convert("L"), dtype=np.float32)
    return round(float(np.mean(gray)), 1)


def _parse_timestamp(stem: str) -> float:
    parts = stem.split("_")
    if len(parts) >= 2:
        try:
            return float(parts[1])
        except ValueError:
            pass
    return 0.0
