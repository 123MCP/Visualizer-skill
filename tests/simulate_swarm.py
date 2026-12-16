#!/usr/bin/env python3
"""Run a short live file and swarm choreography against a running visualizer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKSPACE = Path(r"C:\Users\mukun\.gemini\antigravity\skills\visualizer")
SIM_FILE_NAME = "_sim_visualizer_test.py"

AGENTS = (
    {
        "name": "W1:Watcher",
        "id": "W1:Watcher",
        "file": "backend/watcher.py",
        "task": "Tracing live file events and unified diff delivery through the workspace watcher.",
    },
    {
        "name": "W4:MainHive",
        "id": "W4:MainHive",
        "file": "frontend/src/engine/swarm/MainHive.ts",
        "task": "Mapping file nodes into the Main Hive and validating agent return paths.",
    },
    {
        "name": "W7:GLSLShaders",
        "id": "W7:GLSLShaders",
        "file": "frontend/src/engine/shaders/PointCloudShaders.ts",
        "task": "Monitoring monochrome point-cloud shader pulses across add, modify, and remove events.",
    },
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate three simulated agents, a captured and resolved error, and a temporary file in a live Visualizer session."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help=f"Workspace monitored by Visualizer (default: {DEFAULT_WORKSPACE}).",
    )
    parser.add_argument("--port", type=int, default=4173, help="Visualizer port (default: 4173).")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback multiplier greater than zero (default: 1.0).")
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be greater than zero")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def wait(seconds: float, speed: float) -> None:
    time.sleep(seconds / speed)


def ensure_server(port: int) -> None:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/health", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            data = json.loads(response.read().decode("utf-8"))
            if response.status != 200 or data.get("status") != "ok":
                raise RuntimeError("Visualizer health endpoint did not return status=ok")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Visualizer is not reachable at 127.0.0.1:{port}") from exc


def emit(agent: dict[str, str], status: str, workspace: Path, port: int, error_msg: str | None = None) -> None:
    command = [
        sys.executable,
        str(SKILL_ROOT / "emit_event.py"),
        "--workspace",
        str(workspace),
        "--agent",
        agent["name"],
        "--id",
        agent["id"],
        "--role",
        "worker",
        "--status",
        status,
        "--task",
        agent["task"] if status == "working" else f"{status.title()} simulation choreo for {agent['file']}",
        "--file",
        agent["file"],
        "--port",
        str(port),
    ]
    if error_msg:
        command.extend(["--error-msg", error_msg, "--error-line", "42"])
    subprocess.run(command, cwd=SKILL_ROOT, check=True, timeout=8)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workspace = args.workspace.expanduser().resolve()
    if not workspace.is_dir():
        raise SystemExit(f"Workspace directory does not exist: {workspace}")

    sim_file = workspace / SIM_FILE_NAME
    if sim_file.exists():
        raise SystemExit(f"Refusing to overwrite existing simulation path: {sim_file}")

    ensure_server(args.port)
    file_created = False
    try:
        for agent in AGENTS:
            emit(agent, "working", workspace, args.port)

        # Give the live stage a moment to show the agents launching from the hive.
        wait(1.5, args.speed)
        file_created = True
        sim_file.write_text(
            "# temporary visualizer choreography file\n"
            "def simulated_signal():\n"
            "    return 'created'\n",
            encoding="utf-8",
        )
        print(f"[sim] added {SIM_FILE_NAME}")
        wait(2.0, args.speed)

        sim_file.write_text(
            "# temporary visualizer choreography file, revised\n"
            "def simulated_signal():\n"
            "    phase = 'modified'\n"
            "    return f'live-{phase}'\n"
            "\n"
            "SIMULATION_REVISION = 2\n",
            encoding="utf-8",
        )
        print(f"[sim] modified {SIM_FILE_NAME}")
        wait(2.0, args.speed)

        failing_agent = AGENTS[-1]
        emit(failing_agent, "error", workspace, args.port, "Simulated SyntaxError in _sim_visualizer_test.py")
        print("[sim] error emitted; allowing ErrorNexus flight")
        wait(2.5, args.speed)
        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/errors", timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        match = next((error for error in payload.get("errors", []) if error.get("agentId") == failing_agent["id"]), None)
        if match:
            request = urllib.request.Request(f"http://127.0.0.1:{args.port}/api/errors/{match['id']}", method="DELETE")
            with urllib.request.urlopen(request, timeout=3):
                pass
            print("[sim] error resolved")

        for agent in AGENTS:
            emit(agent, "completed", workspace, args.port)
        print("[sim] all agents completed")
        wait(2.5, args.speed)

        sim_file.unlink(missing_ok=True)
        file_created = False
        print(f"[sim] removed {SIM_FILE_NAME}")
        wait(2.0, args.speed)
        return 0
    finally:
        if file_created:
            try:
                sim_file.unlink(missing_ok=True)
                print(f"[sim] cleanup removed {SIM_FILE_NAME}")
            except OSError as exc:
                print(f"[sim] cleanup could not remove {sim_file}: {exc}", file=sys.stderr)
        for agent in AGENTS:
            try:
                emit(agent, "idle", workspace, args.port)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"[sim] cleanup could not return {agent['name']} to idle: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
