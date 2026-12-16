"""Live release-gate test for the built UI, REST, WebSocket, watcher, and swarm."""

from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from websockets.sync.client import connect as websocket_connect


SKILL_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = SKILL_ROOT / "tests" / "simulate_swarm.py"
EXPECTED_AGENT_IDS = {"W1:Watcher", "W4:MainHive", "W7:GLSLShaders"}


def _free_local_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(url: str, *, method: str = "GET", payload: dict | None = None, timeout: float = 4.0):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


def _wait_for_health(port: int, process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + 20
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(f"Visualizer exited early ({process.returncode}):\n{log_path.read_text(errors='replace')}")
        try:
            status, body = _request(f"http://127.0.0.1:{port}/api/health", timeout=1)
            if status == 200 and json.loads(body).get("status") == "ok":
                return
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(0.2)
    raise AssertionError(f"Visualizer did not become healthy: {last_error}\n{log_path.read_text(errors='replace')}")


def _recv_type(websocket, expected_type: str, timeout: float = 4.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = json.loads(websocket.recv(timeout=max(0.1, deadline - time.monotonic())))
        if message.get("type") == expected_type:
            return message
    raise AssertionError(f"Timed out waiting for WebSocket {expected_type!r}")


def test_live_release_gate(tmp_path: Path) -> None:
    workspace = tmp_path / "watched_workspace"
    workspace.mkdir()
    (workspace / "backend").mkdir()
    (workspace / "backend" / "seed.py").write_text("SEED = True\n", encoding="utf-8")
    isolated_home = tmp_path / "isolated_home"
    isolated_home.mkdir()
    quota_path = isolated_home / ".visualizer" / "quota.json"

    port = _free_local_port()
    env = os.environ.copy()
    env["VISUALIZER_WORKSPACE"] = str(workspace)
    env["USERPROFILE"] = str(isolated_home)
    env["HOME"] = str(isolated_home)
    env["HOMEDRIVE"] = isolated_home.drive or "C:"
    env["HOMEPATH"] = str(isolated_home)[len(isolated_home.drive):] if isolated_home.drive else str(isolated_home)
    log_path = tmp_path / "visualizer-server.log"
    process: subprocess.Popen | None = None
    simulator: subprocess.Popen | None = None

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [sys.executable, str(SKILL_ROOT / "launch.py"), "--workspace", str(workspace), "--port", str(port)],
                cwd=SKILL_ROOT,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        _wait_for_health(port, process, log_path)

        status, html_bytes = _request(f"http://127.0.0.1:{port}/")
        html = html_bytes.decode("utf-8")
        assert status == 200
        assert '<div id="root"></div>' in html
        assets = re.findall(r'(?:src|href)="(/assets/[^\"]+)"', html)
        assert any(asset.endswith(".js") for asset in assets), "built JavaScript asset is absent from the static entry"
        assert any(asset.endswith(".css") for asset in assets), "built CSS asset is absent from the static entry"
        for asset in assets:
            asset_status, _ = _request(f"http://127.0.0.1:{port}{asset}")
            assert asset_status == 200, f"static asset failed: {asset}"

        status, health_bytes = _request(f"http://127.0.0.1:{port}/api/health")
        health = json.loads(health_bytes)
        assert status == 200 and health["status"] == "ok"

        docs_status, docs_bytes = _request(f"http://127.0.0.1:{port}/api/docs")
        docs = json.loads(docs_bytes)["docs"]
        assert docs_status == 200 and any(doc["name"] == "README.md" for doc in docs)
        readme = next(doc for doc in docs if doc["name"] == "README.md")
        content_status, content_bytes = _request(f"http://127.0.0.1:{port}/api/docs/content?id={readme['id']}")
        doc_content = json.loads(content_bytes)
        assert content_status == 200 and doc_content["content"].startswith("#")
        assert doc_content["headings"] and doc_content["headings"][0]["slug"]
        try:
            _request(f"http://127.0.0.1:{port}/api/docs/content?id=..%2F..%2FREADME.md")
            raise AssertionError("traversal document id was accepted")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404

        with websocket_connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5, close_timeout=2) as websocket:
            snapshot = json.loads(websocket.recv(timeout=5))
            assert snapshot["type"] == "snapshot"
            assert snapshot["errors"] == []
            assert all("\\" not in file["path"] for file in snapshot["files"])

            client_ts = int(time.time() * 1000)
            websocket.send(json.dumps({"type": "ping", "clientTs": client_ts}))
            pong = _recv_type(websocket, "pong")
            assert pong["clientTs"] == client_ts
            assert isinstance(pong["serverTs"], (int, float)) and pong["serverTs"] > 0

            status, quota_bytes = _request(f"http://127.0.0.1:{port}/api/quota")
            initial_quota = json.loads(quota_bytes)
            assert status == 200
            updated_quota = {
                **initial_quota,
                "model": "E2E ISOLATED MODEL",
                "weeklyUsed": 17,
                "weeklyLimit": 250,
                "hourlyUsed": 3,
                "hourlyLimit": 45,
            }
            status, put_bytes = _request(f"http://127.0.0.1:{port}/api/quota", method="PUT", payload=updated_quota)
            assert status == 200 and json.loads(put_bytes) == updated_quota
            assert _recv_type(websocket, "quota_update")["quota"] == updated_quota
            status, persisted_bytes = _request(f"http://127.0.0.1:{port}/api/quota")
            assert status == 200 and json.loads(persisted_bytes) == updated_quota
            assert quota_path.is_file(), "quota state was not written to the isolated home directory"

            simulator = subprocess.Popen(
                [sys.executable, str(SIMULATOR), "--workspace", str(workspace), "--port", str(port), "--speed", "4.0"],
                cwd=SKILL_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            frames: list[dict] = []
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if simulator.poll() is not None:
                    # Drain already-buffered frames before leaving the collection loop.
                    for _ in range(16):
                        try:
                            frames.append(json.loads(websocket.recv(timeout=0.15)))
                        except TimeoutError:
                            break
                    break
                try:
                    frames.append(json.loads(websocket.recv(timeout=0.4)))
                except TimeoutError:
                    continue
            if simulator.poll() is None:
                simulator.kill()
                output, _ = simulator.communicate(timeout=5)
                raise AssertionError(f"Simulator timed out. Output:\n{output}")
            output, _ = simulator.communicate(timeout=5)
            assert simulator.returncode == 0, f"Simulator failed ({simulator.returncode}):\n{output}"

            file_types = {frame.get("type") for frame in frames}
            assert {"file_added", "file_modified", "file_removed"}.issubset(file_types), f"missing file lifecycle events: {file_types}\n{output}"
            modified = next(frame for frame in frames if frame.get("type") == "file_modified")
            assert modified["diff"].strip(), "file_modified frame did not include a unified diff"
            assert modified["linesAdded"] > 0
            assert all("\\" not in frame["path"] for frame in frames if str(frame.get("type", "")).startswith("file_"))

            agent_frames = [frame for frame in frames if frame.get("type") == "agent_update"]
            error_frames = [frame for frame in frames if frame.get("type") in {"error_added", "error_resolved"}]
            assert any(frame.get("type") == "error_added" and frame.get("error", {}).get("message", "").startswith("Simulated SyntaxError") for frame in error_frames), f"error was not captured: {error_frames}\n{output}"
            assert any(frame.get("type") == "error_resolved" for frame in error_frames), f"simulated error was not resolved: {error_frames}\n{output}"
            observed = {(frame["id"], frame["status"]) for frame in agent_frames}
            for agent_id in EXPECTED_AGENT_IDS:
                assert (agent_id, "working") in observed, f"no working event for {agent_id}: {observed}"
                assert (agent_id, "completed") in observed, f"no completed event for {agent_id}: {observed}"
                assert (agent_id, "idle") in observed, f"simulator did not clean up {agent_id}: {observed}"
            assert not (workspace / "_sim_visualizer_test.py").exists(), "simulator left its temporary file behind"
    finally:
        if simulator is not None and simulator.poll() is None:
            simulator.terminate()
            try:
                simulator.wait(timeout=5)
            except subprocess.TimeoutExpired:
                simulator.kill()
                simulator.wait(timeout=5)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
