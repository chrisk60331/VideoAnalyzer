"""YOLO object detection on video frames sampled at 1 FPS."""

import logging
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from src.models import FrameDetection, ObjectSpan

_log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "yolo26n.pt"
_model: YOLO | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(str(MODEL_PATH))
    return _model


def detect_frames(frames_dir: Path, conf: float = 0.25) -> list[FrameDetection]:
    """Run YOLO on all extracted frame images. Returns per-frame detections."""
    model = get_model()
    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    detections: list[FrameDetection] = []

    for frame_file in frame_files:
        timestamp = _parse_frame_timestamp(frame_file.stem)
        image = Image.open(frame_file).convert("RGB")
        results = model(image, conf=conf, verbose=False)
        result = results[0]

        labels = []
        confidences = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            labels.append(result.names[class_id])
            confidences.append(round(float(box.conf[0]), 3))

        detections.append(FrameDetection(
            timestamp=timestamp,
            labels=labels,
            confidences=confidences,
        ))

    _log.info("Detected objects in %d frames", len(detections))
    return detections


def build_object_timeline(detections: list[FrameDetection]) -> list[ObjectSpan]:
    """Aggregate per-frame detections into object appearance spans."""
    spans: dict[str, dict] = {}

    for det in detections:
        for label, conf in zip(det.labels, det.confidences):
            if label not in spans:
                spans[label] = {
                    "first_seen": det.timestamp,
                    "last_seen": det.timestamp,
                    "frame_count": 0,
                    "peak_confidence": 0.0,
                }
            s = spans[label]
            s["last_seen"] = det.timestamp
            s["frame_count"] += 1
            s["peak_confidence"] = max(s["peak_confidence"], conf)

    return [
        ObjectSpan(label=label, **data)
        for label, data in sorted(spans.items(), key=lambda x: -x[1]["frame_count"])
    ]


def _parse_frame_timestamp(stem: str) -> float:
    """Parse 'frame_00042' → 42.0 seconds."""
    parts = stem.split("_")
    if len(parts) >= 2:
        try:
            return float(parts[1])
        except ValueError:
            pass
    return 0.0
