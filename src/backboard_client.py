"""Backboard SDK client initialization and async bridging."""

import asyncio
import os
import threading
from typing import Optional

from backboard import BackboardClient


_assistant_id: Optional[str] = None

ASSISTANT_NAME = "VideoAnalyzer"
ASSISTANT_DESCRIPTION = (
    "AI video analysis assistant. Answers questions about uploaded videos using "
    "transcripts, detected objects, scene analysis, color palettes, and audio segments."
)


def _get_api_key() -> str:
    api_key = os.environ.get("BACKBOARD_API_KEY")
    if not api_key:
        raise ValueError("BACKBOARD_API_KEY environment variable is required")
    return api_key


def get_client() -> BackboardClient:
    return BackboardClient(api_key=_get_api_key())


def _run_in_new_loop(coro):
    container = {"result": None, "error": None}

    def _runner():
        try:
            container["result"] = asyncio.run(coro)
        except Exception as exc:
            container["error"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()

    if container["error"] is not None:
        raise container["error"]
    return container["result"]


def run_async(coro):
    """Run an async coroutine from synchronous Flask context."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    return _run_in_new_loop(coro)


def get_assistant_id() -> str:
    """Return the cached assistant ID, initializing on first call."""
    global _assistant_id
    if _assistant_id is None:
        _assistant_id = run_async(_get_or_create_assistant())
    return _assistant_id


async def _get_or_create_assistant() -> str:
    from src.assistant.tools import TOOLS
    from src.assistant.setup import SYSTEM_PROMPT

    explicit = os.environ.get("BACKBOARD_ASSISTANT_ID")
    if explicit:
        return explicit

    client = get_client()
    assistants = await client.list_assistants()
    for a in assistants:
        if a.name.strip().lower() == ASSISTANT_NAME.lower():
            return a.assistant_id

    assistant = await client.create_assistant(
        name=ASSISTANT_NAME,
        description=ASSISTANT_DESCRIPTION,
        system_prompt=SYSTEM_PROMPT,
        tools=TOOLS,
    )
    return assistant.assistant_id
