"""Audio transcription — ffmpeg audio extraction + faster-whisper VTT generation."""

import subprocess
from pathlib import Path

TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"


def transcribe_video(video_id: str) -> str:
    """Extract audio from video and generate VTT transcript via faster-whisper."""
    out_dir = TMP_DIR / video_id

    vtt_files = sorted(out_dir.glob("*.vtt"))
    if vtt_files:
        return vtt_files[0].read_text(encoding="utf-8")

    if not has_audio_stream(video_id):
        vtt_text = "WEBVTT\n\n"
        (out_dir / "transcript.vtt").write_text(vtt_text, encoding="utf-8")
        return vtt_text

    video_path = _find_video(video_id)
    return _whisper_transcribe(video_id, video_path)


def get_transcript(video_id: str) -> str:
    """Return existing VTT text for a video, or empty string."""
    out_dir = TMP_DIR / video_id
    vtt_path = out_dir / "transcript.vtt"
    if vtt_path.exists():
        return vtt_path.read_text(encoding="utf-8")
    vtt_files = sorted(out_dir.glob("*.vtt"))
    if vtt_files:
        return vtt_files[0].read_text(encoding="utf-8")
    return ""


def _find_video(video_id: str) -> Path:
    out_dir = TMP_DIR / video_id
    for ext in (".mp4", ".mov", ".webm", ".avi", ".mkv"):
        p = out_dir / f"source{ext}"
        if p.exists():
            return p
    for f in out_dir.iterdir():
        if f.suffix.lower() in (".mp4", ".mov", ".webm", ".avi", ".mkv"):
            return f
    raise FileNotFoundError(f"No video file found in {out_dir}")


def has_audio_stream(video_id: str) -> bool:
    """Check if the video file contains an audio stream."""
    video_path = _find_video(video_id)
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0",
         str(video_path)],
        capture_output=True, text=True, timeout=30,
    )
    return bool(result.stdout.strip())


def extract_audio(video_id: str) -> Path | None:
    """Extract audio as 16kHz mono WAV. Returns the audio path, or None if no audio stream."""
    out_dir = TMP_DIR / video_id
    audio_path = out_dir / "audio.wav"

    if audio_path.exists():
        return audio_path

    if not has_audio_stream(video_id):
        return None

    video_path = _find_video(video_id)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(audio_path),
        ],
        capture_output=True,
        timeout=300,
    )

    if not audio_path.exists():
        return None

    return audio_path


def _whisper_transcribe(video_id: str, video_path: Path) -> str:
    """Generate VTT transcript using faster-whisper."""
    import os
    out_dir = TMP_DIR / video_id
    audio_path = extract_audio(video_id)

    from faster_whisper import WhisperModel

    model_size = os.environ.get("WHISPER_MODEL", "base")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True,
    )

    vtt_lines = ["WEBVTT", ""]
    vad_segments = []

    for seg in segments:
        start = _format_vtt_time(seg.start)
        end = _format_vtt_time(seg.end)
        vtt_lines.append(f"{start} --> {end}")
        vtt_lines.append(seg.text.strip())
        vtt_lines.append("")
        vad_segments.append({"start": seg.start, "end": seg.end})

    vtt_text = "\n".join(vtt_lines)

    vtt_path = out_dir / "transcript.vtt"
    vtt_path.write_text(vtt_text, encoding="utf-8")

    import json
    vad_path = out_dir / "vad_segments.json"
    vad_path.write_text(json.dumps(vad_segments))

    return vtt_text


def _format_vtt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
