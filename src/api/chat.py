"""Chat endpoint — task-polling pattern with tool call handling."""

import json
import logging
import re
import threading
import uuid
from pathlib import Path

from flask import Blueprint, request, jsonify, current_app

from src.backboard_client import get_client, get_assistant_id, run_async
from src.services.tool_handler import handle_tool_call

_log = logging.getLogger(__name__)

chat_bp = Blueprint("chat", __name__, url_prefix="/api/chat")

_TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"
_TASK_DIR = _TMP_DIR / ".chat_tasks"
_TASK_DIR.mkdir(parents=True, exist_ok=True)


def _load_video_context(video_id: str) -> str | None:
    """Load the context_document from a video's analysis."""
    analysis_path = _TMP_DIR / video_id / "analysis.json"
    if not analysis_path.exists():
        return None
    try:
        import json as _json
        data = _json.loads(analysis_path.read_text())
        return data.get("context_document", "")
    except Exception:
        return None


def _task_path(task_id: str) -> Path:
    return _TASK_DIR / f"{task_id}.json"


def _write_task(task_id: str, data: dict):
    import time
    data["_ts"] = time.time()
    _task_path(task_id).write_text(json.dumps(data))


def _read_task(task_id: str) -> dict | None:
    p = _task_path(task_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _delete_task(task_id: str):
    _task_path(task_id).unlink(missing_ok=True)


def _get(obj, key, default=None):
    """Access attribute or dict key transparently."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_tool_call(tc) -> tuple:
    """Extract (tool_call_id, function_name, arguments) from a tool call object."""
    tc_id = _get(tc, "id") or _get(tc, "tool_call_id")
    func = _get(tc, "function") or {}
    if isinstance(func, dict):
        name = func.get("name", "")
        raw_args = func.get("parsed_arguments") or func.get("arguments", "{}")
    else:
        name = getattr(func, "name", "")
        raw_args = getattr(func, "parsed_arguments", None) or getattr(func, "arguments", "{}")

    if isinstance(raw_args, str):
        args = json.loads(raw_args)
    else:
        args = raw_args or {}

    return tc_id, name, args


@chat_bp.route("", methods=["POST"])
def send_message():
    data = request.get_json(silent=True) or {}
    thread_id = data.get("thread_id")
    content = data.get("content", "")
    video_id = data.get("video_id", "")

    if not thread_id or not content:
        return jsonify({"error": "thread_id and content are required"}), 400

    if video_id:
        context = _load_video_context(video_id)
        if context:
            content = f"[VIDEO ANALYSIS CONTEXT]\n{context}\n[END CONTEXT]\n\nUser question: {content}\n\n[video_id: {video_id}]"
        else:
            content += f"\n\n[video_id: {video_id}]"

    task_id = uuid.uuid4().hex[:12]
    _write_task(task_id, {"status": "running", "content": None, "error": None})

    app = current_app._get_current_object()

    def _run():
        with app.app_context():
            try:
                result = run_async(_chat_loop(thread_id, content))
                _write_task(task_id, {
                    "status": "done",
                    "content": result.get("content", ""),
                    "error": None,
                })
            except Exception as e:
                _log.exception("Chat task %s failed", task_id)
                _write_task(task_id, {"status": "error", "content": None, "error": str(e)})

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return jsonify({"task_id": task_id, "status": "running"}), 202


_TASK_MAX_AGE = 600


@chat_bp.route("/task/<task_id>", methods=["GET"])
def poll_task(task_id: str):
    import time
    task = _read_task(task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404

    if task["status"] == "done":
        _delete_task(task_id)
        return jsonify({"status": "done", "content": task["content"]})

    if task["status"] == "error":
        _delete_task(task_id)
        return jsonify({"status": "error", "error": task["error"]}), 500

    age = time.time() - task.get("_ts", 0)
    if age > _TASK_MAX_AGE:
        _delete_task(task_id)
        return jsonify({"status": "error", "error": "Processing timed out"}), 500

    return jsonify({"status": "running"})


async def _recover_dangling_tool_calls(thread_id: str, error_msg: str) -> bool:
    """Submit dummy responses for dangling tool calls to unblock the thread."""
    match = re.findall(r"(call_\w+)", error_msg)
    if not match:
        return False

    import httpx
    client = get_client()
    _log.warning("Recovering %d dangling tool call(s) on thread %s", len(match), thread_id)

    async with httpx.AsyncClient() as http:
        resp = await http.get(
            f"{client.base_url}/threads/{thread_id}",
            headers={"X-API-Key": client.api_key},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

    run_id = None
    for msg in reversed(data.get("messages", [])):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            run_id = msg.get("run_id")
            break

    if not run_id:
        return False

    tool_outputs = [
        {
            "tool_call_id": tc_id,
            "output": json.dumps({"success": False, "message": "Previous operation was interrupted."}),
        }
        for tc_id in match
    ]
    await client.submit_tool_outputs(
        thread_id=thread_id,
        run_id=run_id,
        tool_outputs=tool_outputs,
    )
    return True


async def _chat_loop(thread_id: str, content: str, _retry: bool = True) -> dict:
    """Send message, handle tool calls, return final response."""
    client = get_client()

    try:
        response = await client.add_message(
            thread_id=thread_id,
            content=content,
            stream=False,
        )
    except Exception as exc:
        err = str(exc)
        if "tool_call_ids did not have response messages" in err and _retry:
            recovered = await _recover_dangling_tool_calls(thread_id, err)
            if recovered:
                return await _chat_loop(thread_id, content, _retry=False)
        raise

    max_iterations = 10
    iteration = 0
    last_tool_results = []

    while (
        _get(response, "status") == "REQUIRES_ACTION"
        and _get(response, "tool_calls")
        and iteration < max_iterations
    ):
        iteration += 1
        tool_outputs = []
        last_tool_results = []

        for tc in response.tool_calls:
            tc_id, name, args = _extract_tool_call(tc)
            output = handle_tool_call(name, args)
            tool_outputs.append({"tool_call_id": tc_id, "output": output})
            last_tool_results.append({"tool": name, "output": output})

        try:
            response = await client.submit_tool_outputs(
                thread_id=thread_id,
                run_id=_get(response, "run_id"),
                tool_outputs=tool_outputs,
            )
        except Exception as exc:
            _log.warning("submit_tool_outputs timed out: %s", exc)
            summary = _build_fallback_summary(last_tool_results)
            return {"content": summary, "status": "COMPLETED"}

    return {
        "content": _get(response, "content") or "",
        "status": _get(response, "status") or "COMPLETED",
    }


def _build_fallback_summary(tool_results: list[dict]) -> str:
    parts = []
    for tr in tool_results:
        try:
            data = json.loads(tr["output"])
            msg = data.get("message", "")
            if msg:
                parts.append(msg)
        except (json.JSONDecodeError, KeyError):
            pass
    return " ".join(parts) if parts else "Processing completed."
