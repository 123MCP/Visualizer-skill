#!/usr/bin/env python3
"""CLI launcher for the Antigravity Visualizer backend server."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent


def ensure_skill_root_on_path() -> None:
    """Ensure the visualizer skill root is on sys.path and PYTHONPATH."""
    root_str = str(SKILL_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing_pythonpath.split(os.pathsep) if p]
    if root_str not in parts:
        os.environ["PYTHONPATH"] = (
            os.pathsep.join([root_str, *parts]) if parts else root_str
        )


def resolve_workspace(workspace_arg: str) -> Path:
    """Resolve and validate the target workspace directory."""
    resolved = Path(workspace_arg).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Workspace path does not exist: {resolved}")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Workspace path is not a directory: {resolved}")
    return resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for launch.py."""
    parser = argparse.ArgumentParser(
        prog="launch.py",
        description="Launch the Antigravity Visualizer server on 127.0.0.1.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Target workspace path to monitor (default: '.').",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=4173,
        help="Port on 127.0.0.1 to bind (default: 4173).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open http://localhost:<port> in the default browser.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for launching the Visualizer FastAPI/WebSocket server."""
    args = parse_args(argv)
    try:
        workspace_path = resolve_workspace(args.workspace)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"[visualizer] error: {exc}", file=sys.stderr)
        return 1

    ensure_skill_root_on_path()
    os.environ["VISUALIZER_WORKSPACE"] = str(workspace_path)

    import uvicorn

    url = f"http://localhost:{args.port}"
    print(f"[visualizer] workspace: {workspace_path}")
    print(f"[visualizer] server:    {url} (127.0.0.1:{args.port})")

    if args.open:
        timer = threading.Timer(0.75, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    uvicorn.run(
        "backend.server:app",
        host="127.0.0.1",
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
