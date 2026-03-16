"""Audio analysis — silence detection, energy curve, speech/non-speech segmentation."""

import json
import logging
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from src.models import AudioSegment

_log = logging.getLogger(__name__)

TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"


def analyze_audio(video_id: str) -> list[AudioSegment]:
    """Run silence detection and combine with VAD data to classify audio segments."""
    out_dir = TMP_DIR / video_id
    audio_path = out_dir / "audio.wav"

    if not audio_path.exists():
        return []

    silences = _detect_silences(audio_path)
    vad_segments = _load_vad_segments(out_dir)
    energy_segments = _compute_energy_segments(audio_path)
    duration = _get_audio_duration(audio_path)

    return _merge_segments(silences, vad_segments, energy_segments, duration)


def _detect_silences(audio_path: Path, noise_db: int = -30, min_duration: float = 1.0) -> list[dict]:
    """Use ffmpeg silencedetect to find silence periods."""
    cmd = [
        "ffmpeg", "-i", str(audio_path),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_duration}",
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    stderr = result.stderr

    silences = []
    starts = re.findall(r"silence_start:\s*([\d.]+)", stderr)
    ends = re.findall(r"silence_end:\s*([\d.]+)", stderr)

    for i, start in enumerate(starts):
        end = ends[i] if i < len(ends) else None
        if end:
            silences.append({"start": float(start), "end": float(end)})

    return silences


def _load_vad_segments(out_dir: Path) -> list[dict]:
    """Load VAD segments saved during transcription."""
    vad_path = out_dir / "vad_segments.json"
    if not vad_path.exists():
        return []
    try:
        return json.loads(vad_path.read_text())
    except (json.JSONDecodeError, OSError):
        return []


def _compute_energy_segments(audio_path: Path, window_sec: float = 1.0) -> list[dict]:
    """Compute RMS energy per window to identify loud/quiet sections."""
    try:
        with wave.open(str(audio_path), "r") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception:
        return []

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    window_samples = int(sample_rate * window_sec)
    segments = []

    for i in range(0, len(samples), window_samples):
        chunk = samples[i : i + window_samples]
        if len(chunk) == 0:
            break
        rms = float(np.sqrt(np.mean(chunk**2)))
        t = i / sample_rate
        segments.append({"start": t, "end": t + window_sec, "rms": round(rms, 1)})

    return segments


def _get_audio_duration(audio_path: Path) -> float:
    try:
        with wave.open(str(audio_path), "r") as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0


def _merge_segments(
    silences: list[dict],
    vad_segments: list[dict],
    energy_segments: list[dict],
    duration: float,
) -> list[AudioSegment]:
    """Merge silence, VAD, and energy data into classified audio segments."""
    if duration <= 0:
        return []

    resolution = 0.5
    n_slots = int(duration / resolution) + 1
    slot_type = ["unknown"] * n_slots

    for s in silences:
        start_i = int(s["start"] / resolution)
        end_i = int(s["end"] / resolution)
        for i in range(max(0, start_i), min(n_slots, end_i)):
            slot_type[i] = "silence"

    for v in vad_segments:
        start_i = int(v["start"] / resolution)
        end_i = int(v["end"] / resolution)
        for i in range(max(0, start_i), min(n_slots, end_i)):
            slot_type[i] = "speech"

    if energy_segments:
        median_rms = float(np.median([e["rms"] for e in energy_segments]))
        for e in energy_segments:
            start_i = int(e["start"] / resolution)
            end_i = int(e["end"] / resolution)
            is_loud = e["rms"] > median_rms * 1.5
            for i in range(max(0, start_i), min(n_slots, end_i)):
                if slot_type[i] == "unknown" and is_loud:
                    slot_type[i] = "music/noise"

    for i in range(n_slots):
        if slot_type[i] == "unknown":
            slot_type[i] = "music/noise"

    result: list[AudioSegment] = []
    if not slot_type:
        return result

    current_type = slot_type[0]
    current_start = 0.0

    for i in range(1, n_slots):
        if slot_type[i] != current_type:
            result.append(AudioSegment(
                type=current_type,
                start_sec=round(current_start, 1),
                end_sec=round(i * resolution, 1),
            ))
            current_type = slot_type[i]
            current_start = i * resolution

    result.append(AudioSegment(
        type=current_type,
        start_sec=round(current_start, 1),
        end_sec=round(duration, 1),
    ))

    merged: list[AudioSegment] = [result[0]]
    for seg in result[1:]:
        if seg.type == merged[-1].type:
            merged[-1] = AudioSegment(
                type=seg.type,
                start_sec=merged[-1].start_sec,
                end_sec=seg.end_sec,
            )
        else:
            merged.append(seg)

    return merged
