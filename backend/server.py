"""FastAPI + WebSocket server coordinating workspace scan, watcher, quota, telemetry, and swarm events."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import html
import re
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.project_scanner import normalize_rel_path, scan_workspace
from backend.quota import QuotaManager
from backend.swarm_reader import SwarmReader
from backend.telemetry import ProcessTelemetry
from backend.watcher import WorkspaceWatcher

VERSION = "1.0.0"


class QuotaPatchRequest(BaseModel):
    model: str | None = None
    weeklyUsed: int | None = None
    weeklyLimit: int | None = None
    hourlyUsed: int | None = None
    hourlyLimit: int | None = None


class AgentEventRequest(BaseModel):
    type: str | None = None
    id: str
    name: str
    role: Literal["coordinator", "head", "worker"]
    status: Literal["idle", "working", "completed", "error"]
    task: str
    targetFile: str | None = None
    timestamp: float | None = None
    errorMsg: str | None = None
    errorLine: int | None = None


class ErrorCreateRequest(BaseModel):
    id: str | None = None
    source: Literal["agent", "process", "file", "system"]
    title: str
    message: str
    filePath: str | None = None
    line: int | None = None
    agentId: str | None = None
    severity: Literal["error", "critical"] = "error"
    timestamp: float | None = None


class ConnectionManager:
    """Manages active WebSocket clients and broadcasts JSON frames."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self._connections:
            return
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self._connections.discard(ws)


class _VisualizerState:
    """Per-app runtime state with lazy initialization for safe module import."""

    def __init__(self, workspace_path: str | Path, quota_path: str | Path | None) -> None:
        self.workspace_root = Path(workspace_path).expanduser().resolve()
        self.quota_path = quota_path
        self.ws_manager = ConnectionManager()

        self._init_lock = threading.Lock()
        self._quota_manager: QuotaManager | None = None
        self._telemetry: ProcessTelemetry | None = None
        self._swarm_reader: SwarmReader | None = None
        self._watcher: WorkspaceWatcher | None = None

        self._scan_cache: dict[str, Any] | None = None
        self._file_map: dict[str, dict[str, Any]] = {}
        self._space_meta: dict[str, dict[str, Any]] = {}
        self._errors: dict[str, dict[str, Any]] = {}
        self._reported_process_errors: set[str] = set()

    def add_error(self, error: dict[str, Any]) -> dict[str, Any]:
        record = dict(error)
        record["id"] = str(record.get("id") or f"err-{time.time_ns():x}")
        record.setdefault("timestamp", time.time())
        if record.get("filePath"):
            record["filePath"] = normalize_rel_path(str(record["filePath"]))
        self._errors[str(record["id"])] = record
        return dict(record)

    def ensure_initialized(self) -> None:
        if self._quota_manager is not None:
            return
        with self._init_lock:
            if self._quota_manager is not None:
                return
            self._quota_manager = QuotaManager(self.quota_path)
            self._telemetry = ProcessTelemetry(self.workspace_root, self.on_process_update)
            self._swarm_reader = SwarmReader(self.workspace_root, self.on_swarm_event)

    def _ensure_scan_loaded(self) -> None:
        if self._scan_cache is not None:
            return
        with self._init_lock:
            if self._scan_cache is not None:
                return
            scanned = scan_workspace(self.workspace_root)
            self._scan_cache = scanned
            self._file_map = {f["path"]: dict(f) for f in scanned["files"]}
            self._space_meta = {s["id"]: dict(s) for s in scanned["spaces"]}

    @property
    def quota_manager(self) -> QuotaManager:
        self.ensure_initialized()
        assert self._quota_manager is not None
        return self._quota_manager

    @property
    def telemetry(self) -> ProcessTelemetry:
        self.ensure_initialized()
        assert self._telemetry is not None
        return self._telemetry

    @property
    def swarm_reader(self) -> SwarmReader:
        self.ensure_initialized()
        assert self._swarm_reader is not None
        return self._swarm_reader

    async def on_process_update(self, processes: list[dict[str, Any]]) -> None:
        for process in processes:
            code = process.get("exitCode")
            if process.get("status") != "exited" or not isinstance(code, int) or code == 0:
                continue
            error_id = f"process-{process.get('pid')}-{code}"
            if error_id in self._reported_process_errors:
                continue
            self._reported_process_errors.add(error_id)
            error = self.add_error({
                "id": error_id, "source": "process", "title": f"{process.get('name', 'Process')} exited with code {code}",
                "message": str(process.get("cmd", "Tracked workspace process failed")), "filePath": None,
                "line": None, "agentId": None, "severity": "error", "timestamp": time.time(),
            })
            await self.ws_manager.broadcast({"type": "error_added", "error": error})
        await self.ws_manager.broadcast(
            {
                "type": "process_update",
                "processes": processes,
            }
        )

    async def on_swarm_event(self, frame: dict[str, Any]) -> None:
        raw_target = frame.get("targetFile")
        norm_target = normalize_rel_path(str(raw_target)) if raw_target is not None else None
        normalized = {
            "type": "agent_update",
            "id": str(frame["id"]),
            "name": str(frame["name"]),
            "role": str(frame["role"]),
            "status": str(frame["status"]),
            "task": str(frame["task"]),
            "targetFile": norm_target or None,
            "timestamp": float(frame.get("timestamp", time.time())),
        }
        await self.ws_manager.broadcast(normalized)
        if normalized["status"] == "error":
            record = self.add_error({
                "id": f"agent-{normalized['id']}-{int(normalized['timestamp'] * 1000)}",
                "source": "agent",
                "title": f"{normalized['name']} reported an error",
                "message": normalized["task"] or "Agent entered error state",
                "filePath": normalized["targetFile"],
                "line": None,
                "agentId": normalized["id"],
                "severity": "error",
                "timestamp": normalized["timestamp"],
            })
            await self.ws_manager.broadcast({"type": "error_added", "error": record})

    async def on_file_event(self, event: dict[str, Any]) -> None:
        normalized_event = dict(event)
        if "path" in normalized_event:
            normalized_event["path"] = normalize_rel_path(str(normalized_event["path"]))
        self._apply_file_event_to_cache(normalized_event)
        await self.ws_manager.broadcast(normalized_event)

    def _apply_file_event_to_cache(self, event: dict[str, Any]) -> None:
        self._ensure_scan_loaded()
        ev_type = event.get("type")
        rel_path = normalize_rel_path(str(event.get("path", "")))
        space_id = str(event.get("spaceId", "root"))
        zone = str(event.get("zone", "medulla"))
        if not rel_path:
            return

        with self._init_lock:
            if ev_type in ("file_added", "file_modified"):
                full_path = self.workspace_root / rel_path
                try:
                    size = int(full_path.stat().st_size)
                except OSError:
                    size = int(self._file_map.get(rel_path, {}).get("size", 0))

                was_present = rel_path in self._file_map
                status = "added" if ev_type == "file_added" else "modified"
                self._file_map[rel_path] = {
                    "path": rel_path,
                    "spaceId": space_id,
                    "size": size,
                    "zone": zone,
                    "status": status,
                }

                space = self._space_meta.get(space_id)
                if space is None:
                    self._space_meta[space_id] = {
                        "id": space_id,
                        "name": space_id,
                        "fileCount": 1,
                        "nodeCount": 1 if space_id == "root" else 2,
                        "zone": zone,
                    }
                elif not was_present:
                    space["fileCount"] = int(space["fileCount"]) + 1
                    space["nodeCount"] = int(space["nodeCount"]) + 1

            elif ev_type == "file_removed":
                removed = self._file_map.pop(rel_path, None)
                if removed is not None:
                    space = self._space_meta.get(space_id)
                    if space is not None:
                        space["fileCount"] = max(0, int(space["fileCount"]) - 1)
                        space["nodeCount"] = max(space["fileCount"], int(space["nodeCount"]) - 1)

    def build_snapshot(self) -> dict[str, Any]:
        self.ensure_initialized()
        self._ensure_scan_loaded()
        assert self._scan_cache is not None

        with self._init_lock:
            files = [
                dict(self._file_map[k])
                for k in sorted(self._file_map.keys())
            ]
            spaces = [
                dict(self._space_meta[k])
                for k in sorted(self._space_meta.keys(), key=lambda s: (0 if s == "root" else 1, s))
            ]
            workspace_name = str(self._scan_cache["workspaceName"])
            workspace_path = str(self._scan_cache["workspacePath"])
            stack_tags = list(self._scan_cache["stackTags"])

        raw_agents = self.swarm_reader.get_agents()
        agents = [
            {
                "id": str(a["id"]),
                "name": str(a["name"]),
                "role": str(a["role"]),
                "status": str(a["status"]),
                "task": str(a["task"]),
                "targetFile": a.get("targetFile"),
                "updatedAt": float(a.get("updatedAt", a.get("timestamp", time.time()))),
            }
            for a in raw_agents
        ]

        return {
            "type": "snapshot",
            "workspaceName": workspace_name,
            "workspacePath": workspace_path,
            "stackTags": stack_tags,
            "spaces": spaces,
            "files": files,
            "agents": agents,
            "processes": self.telemetry.get_processes(),
            "quota": self.quota_manager.get_quota(),
            "errors": [dict(error) for error in self._errors.values()],
        }

    async def start_background_services(self) -> None:
        self.ensure_initialized()
        self._ensure_scan_loaded()
        loop = asyncio.get_running_loop()

        if self._watcher is None:
            self._watcher = WorkspaceWatcher(
                self.workspace_root,
                loop,
                self.on_file_event,
                debounce_sec=0.15,
            )
            self._watcher.start()

        await self.telemetry.start()
        await self.swarm_reader.start()

    async def stop_background_services(self) -> None:
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None
        if self._swarm_reader is not None:
            await self._swarm_reader.stop()
        if self._telemetry is not None:
            await self._telemetry.stop()


def _placeholder_html(workspace_path: str) -> str:
    escaped_ws = html.escape(workspace_path)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Visualizer Backend Status</title>
  <style>
    body {{
      background: #05070a;
      color: #e6edf3;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      margin: 0;
      padding: 2.5rem;
    }}
    .card {{
      border: 1px solid #1f2937;
      padding: 1.5rem;
      max-width: 680px;
    }}
    .badge {{
      color: #10b981;
      font-weight: 700;
    }}
    code {{
      color: #93c5fd;
    }}
  </style>
</head>
<body>
  <div class="card">
    <h2>VISUALIZER // BACKEND ONLINE <span class="badge">[OK]</span></h2>
    <p>Version: <code>{VERSION}</code></p>
    <p>Workspace: <code>{escaped_ws}</code></p>
    <p>Endpoints: <code>/ws</code>, <code>/api/health</code>, <code>/api/quota</code>, <code>/api/events</code></p>
  </div>
</body>
</html>"""


def create_app(
    workspace_path: str | Path,
    quota_path: str | Path | None = None,
) -> FastAPI:
    """Create a Visualizer FastAPI instance bound to workspace_path."""
    state = _VisualizerState(workspace_path=workspace_path, quota_path=quota_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await state.start_background_services()
        try:
            yield
        finally:
            await state.stop_background_services()

    fastapi_app = FastAPI(
        title="Visualizer Backend",
        version=VERSION,
        lifespan=lifespan,
    )
    fastapi_app.state.visualizer = state

    def discover_docs() -> list[dict[str, Any]]:
        skill_root = Path(__file__).resolve().parent.parent
        roots = [(state.workspace_root, "workspace")]
        if state.workspace_root.resolve() != skill_root.resolve():
            roots.append((skill_root, "skill"))
        found: dict[str, dict[str, Any]] = {}
        for root, origin in roots:
            candidates: list[Path] = []
            for name in ("README.md", "SKILL.md"):
                candidates.append(root / name)
            docs_dir = root / "docs"
            if docs_dir.is_dir():
                candidates.extend(sorted(docs_dir.glob("*.md")))
            if origin == "workspace":
                try:
                    candidates.extend(p for p in root.glob("*.md") if p.name not in {"README.md", "SKILL.md"})
                except OSError:
                    pass
            for path in candidates:
                try:
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(root.resolve())
                    if not resolved.is_file() or resolved.suffix.lower() != ".md":
                        continue
                    rel = resolved.relative_to(root.resolve()).as_posix()
                    identity = str(resolved).casefold()
                    if identity in found:
                        continue
                    size = resolved.stat().st_size
                    doc_id = f"{origin}:{rel}"
                    found[identity] = {"id": doc_id, "name": resolved.name, "path": rel,
                                  "origin": origin, "size": size, "_file": resolved}
                except (OSError, ValueError):
                    continue
        return list(found.values())[:25]

    @fastapi_app.get("/api/docs")
    async def get_docs() -> dict[str, Any]:
        return {"docs": [{k: v for k, v in item.items() if k != "_file"} for item in discover_docs()]}

    @fastapi_app.get("/api/docs/content")
    async def get_doc_content(id: str) -> dict[str, Any]:
        item = next((doc for doc in discover_docs() if doc["id"] == id), None)
        if item is None:
            raise HTTPException(status_code=404, detail="Document not found")
        try:
            content = item["_file"].read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            raise HTTPException(status_code=404, detail="Document not found")
        headings = []
        used: dict[str, int] = {}
        for match in re.finditer(r"^(#{1,3})\s+(.+?)\s*#*\s*$", content, re.MULTILINE):
            text = match.group(2).strip()
            base = re.sub(r"[^\w\- ]", "", text.lower()).strip().replace(" ", "-") or "section"
            used[base] = used.get(base, 0) + 1
            headings.append({"level": len(match.group(1)), "text": text,
                             "slug": base if used[base] == 1 else f"{base}-{used[base]}"})
        return {k: item[k] for k in ("id", "name", "path")} | {"content": content, "headings": headings}

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/api/health")
    async def get_health() -> dict[str, str]:
        return {
            "status": "ok",
            "workspace": str(state.workspace_root),
            "version": VERSION,
        }

    @fastapi_app.get("/api/quota")
    async def get_quota() -> dict[str, Any]:
        return state.quota_manager.get_quota()

    @fastapi_app.put("/api/quota")
    async def put_quota(body: QuotaPatchRequest) -> dict[str, Any]:
        patch = body.model_dump(exclude_none=True)
        updated = state.quota_manager.update_quota(patch)
        await state.ws_manager.broadcast(
            {
                "type": "quota_update",
                "quota": updated,
            }
        )
        return updated

    @fastapi_app.get("/api/errors")
    async def get_errors() -> dict[str, Any]:
        return {"errors": [dict(error) for error in state._errors.values()]}

    @fastapi_app.post("/api/errors")
    async def post_error(body: ErrorCreateRequest) -> dict[str, Any]:
        payload = body.model_dump(exclude_none=False)
        payload["timestamp"] = float(body.timestamp if body.timestamp is not None else time.time())
        record = state.add_error(payload)
        await state.ws_manager.broadcast({"type": "error_added", "error": record})
        return record

    @fastapi_app.delete("/api/errors/{error_id}")
    async def delete_error(error_id: str) -> dict[str, Any]:
        if state._errors.pop(error_id, None) is None:
            raise HTTPException(status_code=404, detail="Error not found")
        timestamp = time.time()
        await state.ws_manager.broadcast({"type": "error_resolved", "id": error_id, "timestamp": timestamp})
        return {"id": error_id, "resolved": True, "timestamp": timestamp}

    @fastapi_app.delete("/api/errors")
    async def clear_errors() -> dict[str, Any]:
        state._errors.clear()
        timestamp = time.time()
        await state.ws_manager.broadcast({"type": "errors_cleared", "timestamp": timestamp})
        return {"cleared": True, "timestamp": timestamp}

    @fastapi_app.post("/api/events")
    async def post_event(body: AgentEventRequest) -> dict[str, Any]:
        ts = float(body.timestamp) if body.timestamp is not None else time.time()
        event_dict = {
            "type": "agent_update",
            "id": body.id,
            "name": body.name,
            "role": body.role,
            "status": body.status,
            "task": body.task,
            "targetFile": body.targetFile,
            "timestamp": ts,
        }
        agent_frame = state.swarm_reader.update_agent(event_dict)
        await state.ws_manager.broadcast(agent_frame)
        if agent_frame.get("status") == "error":
            record = state.add_error({
                "id": f"agent-{agent_frame['id']}-{int(ts * 1000)}",
                "source": "agent",
                "title": f"{agent_frame['name']} reported an error",
                "message": body.errorMsg or agent_frame["task"] or "Agent entered error state",
                "filePath": agent_frame.get("targetFile"),
                "line": body.errorLine,
                "agentId": agent_frame["id"],
                "severity": "error",
                "timestamp": ts,
            })
            await state.ws_manager.broadcast({"type": "error_added", "error": record})

        if agent_frame.get("status") == "working":
            updated_quota = state.quota_manager.increment_usage(1)
            await state.ws_manager.broadcast(
                {
                    "type": "quota_update",
                    "quota": updated_quota,
                }
            )

        return agent_frame

    @fastapi_app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await state.ws_manager.connect(websocket)
        try:
            await websocket.send_json(state.build_snapshot())
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                if msg.get("type") == "ping":
                    client_ts = msg.get("clientTs", 0)
                    if isinstance(client_ts, (int, float)) and client_ts > 1e11:
                        server_ts: float = round(time.time() * 1000.0, 3)
                    else:
                        server_ts = time.time()
                    await websocket.send_json(
                        {
                            "type": "pong",
                            "clientTs": client_ts,
                            "serverTs": server_ts,
                        }
                    )
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            state.ws_manager.disconnect(websocket)

    static_dir = Path(__file__).resolve().parent / "static"
    if (static_dir / "index.html").is_file():
        fastapi_app.mount(
            "/",
            StaticFiles(directory=str(static_dir), html=True),
            name="static",
        )
    else:
        @fastapi_app.get("/", response_class=HTMLResponse)
        async def root_placeholder() -> HTMLResponse:
            return HTMLResponse(content=_placeholder_html(str(state.workspace_root)))

    return fastapi_app


app = create_app(os.environ.get("VISUALIZER_WORKSPACE", os.getcwd()))
