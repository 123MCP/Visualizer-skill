#!/usr/bin/env python3
"""1-line CLI helper to emit swarm agent telemetry events for Visualizer."""

from __future__ import annotations

import argparse
import http.client
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VALID_ROLES = ("coordinator", "head", "worker")
VALID_STATUSES = ("idle", "working", "completed", "error")


def normalize_target_file(file_arg: str | None) -> str | None:
    """Normalize optional target file path to canonical forward-slash relative path or None."""
    if file_arg is None:
        return None
    cleaned = file_arg.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    normalized = "/".join(parts)
    return normalized if normalized else None


def build_agent_event(
    *,
    agent: str,
    role: str = "worker",
    status: str = "working",
    task: str = "",
    target_file: str | None = None,
    agent_id: str | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Construct an agent_event payload matching contracts/schema.json."""
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role {role!r}; expected one of {VALID_ROLES}")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_STATUSES}")

    resolved_id = (agent_id.strip() if agent_id and agent_id.strip() else agent).strip()
    if not resolved_id:
        raise ValueError("Agent name/id must be non-empty")

    return {
        "type": "agent_update",
        "id": resolved_id,
        "name": agent.strip(),
        "role": role,
        "status": status,
        "task": task,
        "targetFile": normalize_target_file(target_file),
        "timestamp": float(time.time() if timestamp is None else timestamp),
    }


def append_event_jsonl(workspace: str | Path, event: dict[str, Any]) -> Path:
    """Append a single JSON line to <workspace>/.visualizer/events.jsonl."""
    workspace_path = Path(workspace).expanduser().resolve()
    events_dir = workspace_path / ".visualizer"
    events_dir.mkdir(parents=True, exist_ok=True)
    events_path = events_dir / "events.jsonl"
    line = json.dumps(event, ensure_ascii=False) + "\n"
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
    return events_path


def post_event_live(
    event: dict[str, Any],
    *,
    port: int = 4173,
    host: str = "localhost",
    timeout: float = 0.75,
) -> bool:
    """POST event to live Visualizer server; return False silently if offline."""
    url = f"http://{host}:{port}/api/events"
    body = json.dumps(event, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        OSError,
        TimeoutError,
        ValueError,
    ):
        return False


def emit_event(
    *,
    workspace: str | Path = ".",
    agent: str,
    role: str = "worker",
    status: str = "working",
    task: str = "",
    target_file: str | None = None,
    agent_id: str | None = None,
    port: int = 4173,
    post: bool = True,
    error_msg: str | None = None,
    error_line: int | None = None,
) -> dict[str, Any]:
    """Append an agent_update event to JSONL and optionally POST to the live server."""
    event = build_agent_event(
        agent=agent,
        role=role,
        status=status,
        task=task,
        target_file=target_file,
        agent_id=agent_id,
    )
    append_event_jsonl(workspace, event)
    if post:
        post_event_live(event, port=port)
    if status == "error" and error_msg:
        error_record = {
            "id": f"agent-{event['id']}-{int(event['timestamp'] * 1000)}",
            "source": "agent", "title": f"{agent} reported an error", "message": error_msg,
            "filePath": event["targetFile"], "line": error_line, "agentId": event["id"],
            "severity": "error", "timestamp": event["timestamp"],
        }
        append_event_jsonl(workspace, {"type": "error_added", "error": error_record})
        if post:
            request = urllib.request.Request(
                f"http://localhost:{port}/api/errors", data=json.dumps(error_record).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=0.75): pass
            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, ValueError):
                pass
    return event


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for emit_event.py."""
    parser = argparse.ArgumentParser(
        prog="emit_event.py",
        description="Emit an agent_update telemetry event for Visualizer.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Target workspace root (default: '.').",
    )
    parser.add_argument(
        "--agent",
        required=True,
        help="Display name of the agent (e.g. 'W1').",
    )
    parser.add_argument(
        "--id",
        dest="agent_id",
        default=None,
        help="Unique agent identifier (defaults to --agent).",
    )
    parser.add_argument(
        "--role",
        choices=VALID_ROLES,
        default="worker",
        help="Swarm tier role: coordinator | head | worker (default: worker).",
    )
    parser.add_argument(
        "--status",
        choices=VALID_STATUSES,
        required=True,
        help="Lifecycle status: idle | working | completed | error.",
    )
    parser.add_argument(
        "--task",
        default="",
        help="Concise human-readable description of the current task.",
    )
    parser.add_argument(
        "--file",
        dest="target_file",
        default=None,
        help="Workspace-relative file currently targeted by the agent.",
    )
    parser.add_argument("--error-msg", default=None, help="Error message for --status error.")
    parser.add_argument("--error-line", type=int, default=None, help="Optional source line for --status error.")
    parser.add_argument(
        "--port",
        type=int,
        default=4173,
        help="Visualizer server port for live POST delivery (default: 4173).",
    )
    parser.add_argument(
        "--no-post",
        action="store_true",
        help="Write only to .visualizer/events.jsonl without HTTP POST.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    emit_event(
        workspace=args.workspace,
        agent=args.agent,
        agent_id=args.agent_id,
        role=args.role,
        status=args.status,
        task=args.task,
        target_file=args.target_file,
        port=args.port,
        post=not args.no_post,
        error_msg=args.error_msg,
        error_line=args.error_line,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
