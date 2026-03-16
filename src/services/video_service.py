"""Video CRUD — manages video records via Backboard memory."""

import json
import logging
from pathlib import Path

from src.backboard_client import get_client, get_assistant_id, run_async
from src.models import Video

_log = logging.getLogger(__name__)

TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"
_VIDEO_TAG = "VIDEO_RECORD"


def create_video(video: Video) -> Video:
    """Store a new video record in Backboard and create a chat thread."""
    async def _run():
        client = get_client()
        assistant_id = get_assistant_id()
        thread = await client.create_thread(assistant_id)
        video.thread_id = str(thread.thread_id)
        await client.add_memory(
            assistant_id=assistant_id,
            content=f"{_VIDEO_TAG}\n{video.model_dump_json()}",
            metadata={"video_id": video.video_id, "filename": video.filename},
        )
        return video

    return run_async(_run())


def update_video(video: Video) -> None:
    """Update a video record in Backboard."""
    async def _run():
        client = get_client()
        assistant_id = get_assistant_id()
        memories = await client.get_memories(assistant_id)
        for mem in memories.memories:
            if hasattr(mem, "content") and _VIDEO_TAG in (mem.content or ""):
                try:
                    payload = mem.content.split("\n", 1)[1]
                    existing = Video.model_validate_json(payload)
                    if existing.video_id == video.video_id:
                        await client.update_memory(
                            assistant_id=assistant_id,
                            memory_id=str(mem.memory_id),
                            content=f"{_VIDEO_TAG}\n{video.model_dump_json()}",
                            metadata={"video_id": video.video_id, "filename": video.filename},
                        )
                        return
                except Exception:
                    continue
        await client.add_memory(
            assistant_id=assistant_id,
            content=f"{_VIDEO_TAG}\n{video.model_dump_json()}",
            metadata={"video_id": video.video_id, "filename": video.filename},
        )

    run_async(_run())


def get_video(video_id: str) -> Video | None:
    """Retrieve a video record, trying local cache first then Backboard."""
    local = _load_local(video_id)
    if local:
        return local

    async def _run():
        client = get_client()
        assistant_id = get_assistant_id()
        memories = await client.get_memories(assistant_id)
        for mem in memories.memories:
            if hasattr(mem, "content") and _VIDEO_TAG in (mem.content or ""):
                try:
                    payload = mem.content.split("\n", 1)[1]
                    v = Video.model_validate_json(payload)
                    if v.video_id == video_id:
                        return v
                except Exception:
                    continue
        return None

    return run_async(_run())


def list_videos() -> list[Video]:
    """List all video records from Backboard."""
    async def _run():
        client = get_client()
        assistant_id = get_assistant_id()
        memories = await client.get_memories(assistant_id)
        videos = []
        for mem in memories.memories:
            if hasattr(mem, "content") and _VIDEO_TAG in (mem.content or ""):
                try:
                    payload = mem.content.split("\n", 1)[1]
                    videos.append(Video.model_validate_json(payload))
                except Exception:
                    continue
        return sorted(videos, key=lambda v: v.created_at, reverse=True)

    return run_async(_run())


def save_local(video: Video) -> None:
    """Cache video record to disk for fast access."""
    out_dir = TMP_DIR / video.video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "video.json"
    meta_path.write_text(video.model_dump_json(indent=2))


def _load_local(video_id: str) -> Video | None:
    meta_path = TMP_DIR / video_id / "video.json"
    if not meta_path.exists():
        return None
    try:
        return Video.model_validate_json(meta_path.read_text())
    except Exception:
        return None
