"""OCR extraction on scene-cut keyframes using easyocr."""

import logging
from pathlib import Path

_log = logging.getLogger(__name__)

_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def extract_text_from_frames(
    frames_dir: Path,
    keyframe_timestamps: list[float],
) -> dict[float, list[str]]:
    """Run OCR on frames at the given timestamps. Returns {timestamp: [text_lines]}."""
    reader = _get_reader()
    results: dict[float, list[str]] = {}

    for ts in keyframe_timestamps:
        frame_num = int(ts)
        frame_path = frames_dir / f"frame_{frame_num:05d}.jpg"
        if not frame_path.exists():
            continue

        try:
            detections = reader.readtext(str(frame_path), detail=0)
            texts = [t.strip() for t in detections if t.strip() and len(t.strip()) > 1]
            if texts:
                results[ts] = texts
                _log.info("OCR at %.1fs: %d texts found", ts, len(texts))
        except Exception as e:
            _log.warning("OCR failed at %.1fs: %s", ts, e)

    return results
