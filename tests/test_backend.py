"""Backend integration and contract test suite for Antigravity Visualizer."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

import emit_event as emit_event_cli
import launch as launch_cli

VALID_ZONES = {"medulla", "cervical_clavicle", "thoracic", "cauda_equina"}


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


async def _wait_until(
    predicate: Any,
    *,
    timeout: float = 4.5,
    interval: float = 0.05,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return bool(predicate())


# ---------------------------------------------------------------------------
# (1) Stack fingerprinting & 4-zone mapping (project_scanner)
# ---------------------------------------------------------------------------
def test_project_scanner_fingerprinting_and_zones(tmp_path: Path) -> None:
    from backend.project_scanner import map_path_to_zone_and_space, scan_workspace

    # Stack manifest files
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "visualizer-demo"\ndependencies = ["fastapi", "pytest"]\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "demo-ui", "dependencies": {"react": "^18.3.0", "vite": "^5.0.0"}}),
        encoding="utf-8",
    )
    (tmp_path / "_quarto.yml").write_text("project:\n  type: website\n", encoding="utf-8")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "core"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")

    # Diverse top-level folders/files across anatomical zones
    sample_files = [
        "README.md",
        "config/settings.yaml",
        "backend/server.py",
        "frontend/src/App.tsx",
        "docs/overview.md",
        "tests/test_unit.py",
        "scripts/bootstrap.py",
        "data/telemetry.csv",
    ]
    for rel in sample_files:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {rel}\n", encoding="utf-8")

    # Ignored directories that must never leak into scan results
    ignored_files = [
        ".git/HEAD",
        ".venv/pyvenv.cfg",
        "venv/pyvenv.cfg",
        "node_modules/pkg/index.js",
        "__pycache__/server.cpython-312.pyc",
        "dist/app.js",
        "build/output.txt",
        ".next/BUILD_ID",
        ".pytest_cache/README.md",
        ".visualizer/events.jsonl",
    ]
    for rel in ignored_files:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("ignored\n", encoding="utf-8")

    result = scan_workspace(tmp_path)

    required_keys = {"workspaceName", "workspacePath", "stackTags", "spaces", "files"}
    assert required_keys.issubset(result.keys())
    assert result["workspaceName"] == tmp_path.name
    assert Path(result["workspacePath"]).resolve() == tmp_path.resolve()

    tags_lower = [tag.lower() for tag in result["stackTags"]]
    assert any("python" in t for t in tags_lower), f"Expected Python tag in {result['stackTags']}"
    assert any(
        any(k in t for k in ("node", "javascript", "typescript", "npm", "react", "vite", "js", "ts"))
        for t in tags_lower
    ), f"Expected Node/JS stack tag in {result['stackTags']}"
    assert any("quarto" in t for t in tags_lower), f"Expected Quarto tag in {result['stackTags']}"

    scanned_paths = {entry["path"].replace("\\", "/") for entry in result["files"]}
    for rel in sample_files:
        assert rel in scanned_paths
    for ignored in ignored_files:
        assert ignored not in scanned_paths
        top_ignored = ignored.split("/")[0]
        assert not any(p.startswith(f"{top_ignored}/") for p in scanned_paths)

    assert len(result["spaces"]) > 0
    for space in result["spaces"]:
        assert {"id", "name", "fileCount", "nodeCount", "zone"}.issubset(space.keys())
        assert space["zone"] in VALID_ZONES
        assert isinstance(space["fileCount"], int) and space["fileCount"] >= 1
        assert isinstance(space["nodeCount"], int)

    for file_entry in result["files"]:
        assert {"path", "spaceId", "size", "zone", "status"}.issubset(file_entry.keys())
        assert file_entry["zone"] in VALID_ZONES
        assert file_entry["status"] == "stable"
        assert isinstance(file_entry["size"], int) and file_entry["size"] >= 0

    # Deterministic zone & space mapping check
    for rel in sample_files:
        first = map_path_to_zone_and_space(rel)
        second = map_path_to_zone_and_space(rel)
        assert first == second
        zone, space_id = first
        assert zone in VALID_ZONES
        assert isinstance(space_id, str) and len(space_id) > 0


# ---------------------------------------------------------------------------
# (2) Live file add / modify / remove + unified diff extraction (watcher)
# ---------------------------------------------------------------------------
def test_workspace_watcher_lifecycle_and_unified_diff(tmp_path: Path) -> None:
    from backend.watcher import WorkspaceWatcher

    initial_file = tmp_path / "src" / "calc.py"
    initial_file.parent.mkdir(parents=True, exist_ok=True)
    initial_file.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        events: list[dict[str, Any]] = []

        async def on_event(evt: dict[str, Any]) -> None:
            events.append(evt)

        watcher = WorkspaceWatcher(tmp_path, loop, on_event, debounce_sec=0.05)
        await _maybe_await(watcher.start())
        try:
            await asyncio.sleep(0.25)

            # 1. Add a new file
            added_file = tmp_path / "src" / "new_feature.py"
            added_file.write_text("x = 1\ny = 2\nz = x + y\n", encoding="utf-8")

            ok_add = await _wait_until(
                lambda: any(
                    e.get("type") == "file_added"
                    and e.get("path", "").replace("\\", "/") == "src/new_feature.py"
                    for e in events
                )
            )
            assert ok_add, f"Expected file_added for src/new_feature.py, got {events}"
            add_evt = next(
                e
                for e in events
                if e.get("type") == "file_added"
                and e.get("path", "").replace("\\", "/") == "src/new_feature.py"
            )
            _assert_file_event_schema(add_evt)
            assert add_evt["linesAdded"] >= 3

            # 2. Modify an existing tracked file and verify unified diff
            await asyncio.sleep(0.2)
            initial_file.write_text(
                "def add(a, b):\n    result = a + b\n    return result\n",
                encoding="utf-8",
            )

            ok_mod = await _wait_until(
                lambda: any(
                    e.get("type") == "file_modified"
                    and e.get("path", "").replace("\\", "/") == "src/calc.py"
                    for e in events
                )
            )
            assert ok_mod, f"Expected file_modified for src/calc.py, got {events}"
            mod_evt = next(
                e
                for e in reversed(events)
                if e.get("type") == "file_modified"
                and e.get("path", "").replace("\\", "/") == "src/calc.py"
            )
            _assert_file_event_schema(mod_evt)
            assert "@@" in mod_evt["diff"]
            assert "+    result = a + b" in mod_evt["diff"]
            assert "-    return a + b" in mod_evt["diff"]
            assert mod_evt["linesAdded"] == 2
            assert mod_evt["linesRemoved"] == 1

            # 3. Remove file
            await asyncio.sleep(0.2)
            added_file.unlink()

            ok_rem = await _wait_until(
                lambda: any(
                    e.get("type") == "file_removed"
                    and e.get("path", "").replace("\\", "/") == "src/new_feature.py"
                    for e in events
                )
            )
            assert ok_rem, f"Expected file_removed for src/new_feature.py, got {events}"
            rem_evt = next(
                e
                for e in reversed(events)
                if e.get("type") == "file_removed"
                and e.get("path", "").replace("\\", "/") == "src/new_feature.py"
            )
            _assert_file_event_schema(rem_evt)
        finally:
            await _maybe_await(watcher.stop())

    asyncio.run(_run())


def _assert_file_event_schema(evt: dict[str, Any]) -> None:
    required = {
        "type",
        "path",
        "spaceId",
        "zone",
        "diff",
        "linesAdded",
        "linesRemoved",
        "timestamp",
    }
    assert required.issubset(evt.keys())
    assert evt["type"] in {"file_added", "file_modified", "file_removed"}
    assert evt["zone"] in VALID_ZONES
    assert isinstance(evt["diff"], str)
    assert isinstance(evt["linesAdded"], int)
    assert isinstance(evt["linesRemoved"], int)
    assert isinstance(evt["timestamp"], (int, float))


# ---------------------------------------------------------------------------
# (3) JSONL swarm dispatch -> working -> completed lifecycle (swarm_reader)
# ---------------------------------------------------------------------------
def test_swarm_reader_jsonl_lifecycle(tmp_path: Path) -> None:
    from backend.swarm_reader import SwarmReader

    async def _run() -> None:
        emitted: list[dict[str, Any]] = []

        async def on_event(evt: dict[str, Any]) -> None:
            emitted.append(evt)

        reader = SwarmReader(tmp_path, on_event)
        await reader.start()
        try:
            # 1. Dispatch (idle)
            emit_event_cli.main(
                [
                    "--workspace",
                    str(tmp_path),
                    "--agent",
                    "W1",
                    "--id",
                    "w1-watcher",
                    "--role",
                    "worker",
                    "--status",
                    "idle",
                    "--task",
                    "Dispatched watcher slice",
                    "--no-post",
                ]
            )
            assert await _wait_until(lambda: len(emitted) >= 1)

            # 2. Working on target file
            emit_event_cli.main(
                [
                    "--workspace",
                    str(tmp_path),
                    "--agent",
                    "W1",
                    "--id",
                    "w1-watcher",
                    "--role",
                    "worker",
                    "--status",
                    "working",
                    "--task",
                    "Editing watcher.py",
                    "--file",
                    "backend/watcher.py",
                    "--no-post",
                ]
            )
            assert await _wait_until(lambda: len(emitted) >= 2)

            # 3. Completed
            emit_event_cli.main(
                [
                    "--workspace",
                    str(tmp_path),
                    "--agent",
                    "W1",
                    "--id",
                    "w1-watcher",
                    "--role",
                    "worker",
                    "--status",
                    "completed",
                    "--task",
                    "Finished watcher.py",
                    "--file",
                    "backend/watcher.py",
                    "--no-post",
                ]
            )
            assert await _wait_until(lambda: len(emitted) >= 3)

            statuses = [frame["status"] for frame in emitted[:3]]
            assert statuses == ["idle", "working", "completed"]

            required_event_keys = {
                "type",
                "id",
                "name",
                "role",
                "status",
                "task",
                "targetFile",
                "timestamp",
            }
            for frame in emitted[:3]:
                assert required_event_keys.issubset(frame.keys())
                assert frame["type"] == "agent_update"
                assert frame["id"] == "w1-watcher"
                assert frame["name"] == "W1"
                assert frame["role"] == "worker"

            assert emitted[0]["targetFile"] is None
            assert emitted[1]["targetFile"] == "backend/watcher.py"
            assert emitted[2]["targetFile"] == "backend/watcher.py"

            agents = reader.get_agents()
            w1 = next((a for a in agents if a["id"] == "w1-watcher"), None)
            assert w1 is not None
            assert {
                "id",
                "name",
                "role",
                "status",
                "task",
                "targetFile",
                "updatedAt",
            }.issubset(w1.keys())
            assert w1["status"] == "completed"
            assert w1["targetFile"] == "backend/watcher.py"
        finally:
            await reader.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# (4) GET / PUT /api/quota persistence to a temp path (server + quota)
# ---------------------------------------------------------------------------
def test_quota_endpoints_and_persistence(tmp_path: Path) -> None:
    from backend.quota import QuotaManager
    from backend.server import create_app

    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    (workspace_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    quota_file = tmp_path / "quota_data" / "quota.json"

    app = create_app(workspace_dir, quota_path=quota_file)
    with TestClient(app) as client:
        get_resp = client.get("/api/quota")
        assert get_resp.status_code == 200
        initial_quota = get_resp.json()
        assert initial_quota == {
            "model": "GEMINI 4 NEON",
            "weeklyUsed": 0,
            "weeklyLimit": 200,
            "hourlyUsed": 0,
            "hourlyLimit": 40,
        }

        patch_payload = {
            "model": "GEMINI 4 ULTRA",
            "weeklyUsed": 18,
            "weeklyLimit": 300,
            "hourlyUsed": 5,
            "hourlyLimit": 60,
        }
        put_resp = client.put("/api/quota", json=patch_payload)
        assert put_resp.status_code == 200
        assert put_resp.json() == patch_payload

        # Posting a working agent event should increment usage
        evt_resp = client.post(
            "/api/events",
            json={
                "type": "agent_update",
                "id": "W2",
                "name": "W2",
                "role": "worker",
                "status": "working",
                "task": "Updating quota.py",
                "targetFile": "backend/quota.py",
                "timestamp": time.time(),
            },
        )
        assert evt_resp.status_code in (200, 201, 202)

        after_work = client.get("/api/quota").json()
        assert after_work["weeklyUsed"] == 19
        assert after_work["hourlyUsed"] == 6

    assert quota_file.exists()
    persisted_disk = json.loads(quota_file.read_text(encoding="utf-8"))
    assert persisted_disk["model"] == "GEMINI 4 ULTRA"
    assert persisted_disk["weeklyUsed"] == 19
    assert persisted_disk["hourlyUsed"] == 6

    # Reload via fresh QuotaManager instance to confirm durable persistence
    reloaded = QuotaManager(quota_file).get_quota()
    assert reloaded == persisted_disk


# ---------------------------------------------------------------------------
# (5) WebSocket snapshot + ping / pong (server TestClient)
# ---------------------------------------------------------------------------
def test_websocket_snapshot_and_ping_pong(tmp_path: Path) -> None:
    from backend.server import create_app

    workspace_dir = tmp_path / "ws_workspace"
    workspace_dir.mkdir()
    (workspace_dir / "pyproject.toml").write_text('[project]\nname = "ws-test"\n', encoding="utf-8")
    (workspace_dir / "app.py").write_text("x = 42\n", encoding="utf-8")
    quota_file = tmp_path / "ws_quota.json"

    app = create_app(workspace_dir, quota_path=quota_file)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        health_body = health.json()
        assert health_body["status"] == "ok"
        assert health_body["version"] == "1.0.0"
        assert Path(health_body["workspace"]).resolve() == workspace_dir.resolve()

        with client.websocket_connect("/ws") as ws:
            snapshot = ws.receive_json()
            assert snapshot["type"] == "snapshot"
            required_snapshot_keys = {
                "type",
                "workspaceName",
                "workspacePath",
                "stackTags",
                "spaces",
                "files",
                "agents",
                "processes",
                "quota",
                "errors",
            }
            assert required_snapshot_keys.issubset(snapshot.keys())
            assert snapshot["workspaceName"] == workspace_dir.name
            assert isinstance(snapshot["files"], list) and len(snapshot["files"]) >= 2
            assert snapshot["errors"] == []

            client_ts = 1734220800123.0
            ws.send_json({"type": "ping", "clientTs": client_ts})

            pong = None
            for _ in range(8):
                frame = ws.receive_json()
                if frame.get("type") == "pong":
                    pong = frame
                    break

            assert pong is not None, "Did not receive pong frame over /ws"
            assert pong["type"] == "pong"
            assert pong["clientTs"] == client_ts
            assert isinstance(pong["serverTs"], (int, float))


def test_launch_cli_arg_parsing_and_workspace_resolution(tmp_path: Path) -> None:
    args = launch_cli.parse_args(["--workspace", str(tmp_path), "--port", "4199", "--open"])
    assert args.port == 4199
    assert args.open is True
    assert launch_cli.resolve_workspace(args.workspace) == tmp_path.resolve()

    with pytest.raises(FileNotFoundError):
        launch_cli.resolve_workspace(str(tmp_path / "nonexistent_dir"))


def test_windows_backslash_path_normalization_across_backend(tmp_path: Path) -> None:
    from backend.server import create_app
    from backend.swarm_reader import SwarmReader

    workspace_dir = tmp_path / "win_norm_ws"
    (workspace_dir / "backend").mkdir(parents=True)
    (workspace_dir / "backend" / "watcher.py").write_text("# watcher\n", encoding="utf-8")
    quota_file = tmp_path / "win_quota.json"

    reader = SwarmReader(workspace_dir)
    frame = reader.update_agent(
        {
            "id": "w-win",
            "name": "W-Win",
            "role": "worker",
            "status": "working",
            "task": "Normalize paths",
            "targetFile": ".\\backend\\\\watcher.py",
        }
    )
    assert frame["targetFile"] == "backend/watcher.py"
    assert "\\" not in frame["targetFile"]

    app = create_app(workspace_dir, quota_path=quota_file)
    with TestClient(app) as client:
        resp = client.post(
            "/api/events",
            json={
                "type": "agent_update",
                "id": "w-post",
                "name": "W-Post",
                "role": "worker",
                "status": "working",
                "task": "Testing POST path normalization",
                "targetFile": "./backend\\watcher.py",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["targetFile"] == "backend/watcher.py"

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            for f in snap["files"]:
                assert "\\" not in f["path"]
            for a in snap["agents"]:
                if a["targetFile"] is not None:
                    assert "\\" not in a["targetFile"]


def test_error_api_lifecycle_and_automatic_agent_capture(tmp_path: Path) -> None:
    from backend.server import create_app
    workspace = tmp_path / "error_workspace"
    workspace.mkdir()
    app = create_app(workspace, quota_path=tmp_path / "quota.json")
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["errors"] == []
            added = client.post("/api/errors", json={
                "source": "file", "title": "Compile failed", "message": "bad token",
                "filePath": "src\\broken.ts", "line": 42, "agentId": None,
                "severity": "critical", "timestamp": 123.0,
            })
            assert added.status_code == 200
            record = added.json()
            assert record["filePath"] == "src/broken.ts" and record["id"]
            assert ws.receive_json()["type"] == "error_added"
            listed = client.get("/api/errors").json()["errors"]
            assert len(listed) == 1 and listed[0]["id"] == record["id"]

            agent = client.post("/api/events", json={
                "type": "agent_update", "id": "bad-agent", "name": "Bad Agent", "role": "worker",
                "status": "error", "task": "SyntaxError", "targetFile": "src\\broken.ts", "timestamp": 124.0,
            })
            assert agent.status_code == 200
            assert ws.receive_json()["type"] == "agent_update"
            event = ws.receive_json()
            assert event["type"] == "error_added" and event["error"]["agentId"] == "bad-agent"
            error_id = event["error"]["id"]
            resolved = client.delete(f"/api/errors/{error_id}")
            assert resolved.status_code == 200
            assert ws.receive_json()["type"] == "error_resolved"
            assert client.delete("/api/errors").status_code == 200
            assert ws.receive_json()["type"] == "errors_cleared"


def test_markdown_docs_index_content_and_safe_ids(tmp_path: Path) -> None:
    from backend.server import create_app
    workspace = tmp_path / "docs_workspace"
    (workspace / "docs").mkdir(parents=True)
    (workspace / "README.md").write_text("# Workspace Guide\n\n## Quick Start\ntext\n", encoding="utf-8")
    (workspace / "docs" / "design.md").write_text("# Design Notes\n", encoding="utf-8")
    app = create_app(workspace, quota_path=tmp_path / "quota.json")
    with TestClient(app) as client:
        listing = client.get("/api/docs")
        assert listing.status_code == 200
        docs = listing.json()["docs"]
        assert any(d["name"] == "README.md" and d["origin"] == "workspace" for d in docs)
        assert any(d["name"] in {"README.md", "SKILL.md"} and d["origin"] == "skill" for d in docs)
        assert any(d["path"] == "docs/design.md" and "/" in d["path"] for d in docs)
        readme = next(d for d in docs if d["name"] == "README.md")
        content = client.get("/api/docs/content", params={"id": readme["id"]})
        assert content.status_code == 200
        assert content.json()["content"].startswith("# Workspace Guide")
        assert content.json()["headings"][0]["slug"] == "workspace-guide"
        assert client.get("/api/docs/content", params={"id": "../../SKILL.md"}).status_code == 404
        assert client.get("/api/docs/content", params={"id": "workspace:../README.md"}).status_code == 404
        assert client.get("/api/quota").status_code == 200
        assert client.get("/").status_code == 200

