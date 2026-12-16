from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
import inspect
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from backend.project_scanner import normalize_rel_path

VALID_ROLES = ("coordinator", "head", "worker")
VALID_STATUSES = ("idle", "working", "completed", "error")

_ROLE_ALIASES: dict[str, str] = {
    "coordinator": "coordinator",
    "orchestrator": "coordinator",
    "master": "coordinator",
    "root": "coordinator",
    "head": "head",
    "lead": "head",
    "supervisor": "head",
    "manager": "head",
    "tier2": "head",
    "worker": "worker",
    "agent": "worker",
    "subagent": "worker",
    "tier3": "worker",
}

_STATUS_ALIASES: dict[str, str] = {
    "idle": "idle",
    "pending": "idle",
    "waiting": "idle",
    "queued": "idle",
    "ready": "idle",
    "dispatch": "idle",
    "dispatched": "idle",
    "working": "working",
    "running": "working",
    "active": "working",
    "in_progress": "working",
    "in-progress": "working",
    "busy": "working",
    "completed": "completed",
    "complete": "completed",
    "done": "completed",
    "finished": "completed",
    "success": "completed",
    "error": "error",
    "failed": "error",
    "failure": "error",
    "crashed": "error",
}


class SwarmReader:
    """Real-time JSONL swarm event tailer and plan.json agent seeder."""

    def __init__(
        self,
        workspace_path: str | Path,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        poll_interval_sec: float = 0.1,
    ) -> None:
        self.workspace_path = Path(workspace_path).expanduser().resolve()
        self.on_event = on_event
        self.poll_interval_sec = max(0.02, float(poll_interval_sec))

        self.events_path = self.workspace_path / ".visualizer" / "events.jsonl"
        self.plan_path = self.workspace_path / "plan.json"

        self._lock = threading.Lock()
        self._agents: dict[str, dict[str, Any]] = {}
        self._offset: int = 0
        self._external_signatures: Counter[tuple[Any, ...]] = Counter()

        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

        self._seed_from_plan()

    @staticmethod
    def _normalize_role(raw_role: Any, fallback: str = "worker") -> str:
        if isinstance(raw_role, str):
            mapped = _ROLE_ALIASES.get(raw_role.strip().lower())
            if mapped in VALID_ROLES:
                return mapped
        return fallback if fallback in VALID_ROLES else "worker"

    @staticmethod
    def _normalize_status(raw_status: Any, fallback: str = "idle") -> str:
        if isinstance(raw_status, str):
            mapped = _STATUS_ALIASES.get(raw_status.strip().lower())
            if mapped in VALID_STATUSES:
                return mapped
        return fallback if fallback in VALID_STATUSES else "idle"

    @staticmethod
    def _normalize_target_file(raw: dict[str, Any], existing: dict[str, Any] | None) -> tuple[bool, str | None]:
        for key in ("targetFile", "file", "target_file", "path"):
            if key in raw:
                val = raw[key]
                if val is None:
                    return True, None
                val_str = normalize_rel_path(str(val))
                return True, (val_str if val_str else None)
        if existing is not None:
            existing_val = existing.get("targetFile")
            if existing_val is None:
                return False, None
            norm_existing = normalize_rel_path(str(existing_val))
            return False, (norm_existing if norm_existing else None)
        return False, None

    @staticmethod
    def _event_signature(frame: dict[str, Any]) -> tuple[Any, ...]:
        return (
            frame["id"],
            frame["role"],
            frame["status"],
            frame["task"],
            frame["targetFile"],
            round(float(frame["timestamp"]), 4),
        )

    def _seed_entry(self, item: Any, default_role: str = "worker") -> None:
        if isinstance(item, str):
            agent_id = item.strip()
            if not agent_id:
                return
            item_dict: dict[str, Any] = {"id": agent_id, "name": agent_id, "role": default_role}
        elif isinstance(item, dict):
            item_dict = item
        else:
            return

        raw_id = (
            item_dict.get("id")
            or item_dict.get("agent")
            or item_dict.get("agentId")
            or item_dict.get("name")
        )
        if raw_id is None:
            return
        agent_id = str(raw_id).strip()
        if not agent_id:
            return

        with self._lock:
            if agent_id in self._agents:
                return
            name = str(item_dict.get("name") or agent_id).strip() or agent_id
            role = self._normalize_role(item_dict.get("role"), fallback=default_role)
            status = self._normalize_status(item_dict.get("status"), fallback="idle")
            task = str(
                item_dict.get("task")
                or item_dict.get("description")
                or item_dict.get("brief")
                or "Idle"
            )
            _, target_file = self._normalize_target_file(item_dict, None)
            raw_ts = item_dict.get("updatedAt", item_dict.get("timestamp"))
            try:
                updated_at = float(raw_ts) if raw_ts is not None else time.time()
            except (TypeError, ValueError):
                updated_at = time.time()

            self._agents[agent_id] = {
                "id": agent_id,
                "name": name,
                "role": role,
                "status": status,
                "task": task,
                "targetFile": target_file,
                "updatedAt": updated_at,
            }

    def _seed_from_plan(self) -> None:
        if not self.plan_path.exists():
            return
        try:
            raw_text = self.plan_path.read_text(encoding="utf-8")
            plan_data = json.loads(raw_text)
        except (OSError, ValueError, json.JSONDecodeError):
            return

        if isinstance(plan_data, list):
            for entry in plan_data:
                self._seed_entry(entry)
            return

        if not isinstance(plan_data, dict):
            return

        if isinstance(plan_data.get("coordinator"), (dict, str)):
            self._seed_entry(plan_data["coordinator"], default_role="coordinator")

        for list_key in ("agents", "roster", "members"):
            entries = plan_data.get(list_key)
            if isinstance(entries, list):
                for entry in entries:
                    self._seed_entry(entry)

        squads = plan_data.get("squads")
        if isinstance(squads, list):
            for squad in squads:
                if not isinstance(squad, dict):
                    continue
                if "head" in squad:
                    self._seed_entry(squad["head"], default_role="head")
                for w_key in ("workers", "agents", "members"):
                    workers = squad.get(w_key)
                    if isinstance(workers, list):
                        for worker in workers:
                            self._seed_entry(worker, default_role="worker")

        waves = plan_data.get("waves")
        if isinstance(waves, list):
            for wave in waves:
                if not isinstance(wave, dict):
                    continue
                for w_key in ("agents", "tasks"):
                    items = wave.get(w_key)
                    if isinstance(items, list):
                        for entry in items:
                            self._seed_entry(entry)

        tasks = plan_data.get("tasks")
        if isinstance(tasks, list):
            for task_entry in tasks:
                if isinstance(task_entry, dict):
                    self._seed_entry(task_entry)

    def _apply_event_unlocked(self, event: dict[str, Any]) -> dict[str, Any]:
        raw_id = event.get("id") or event.get("agent") or event.get("name")
        if raw_id is None or not str(raw_id).strip():
            raise ValueError("Agent event requires a non-empty 'id' or 'name'")
        agent_id = str(raw_id).strip()

        existing = self._agents.get(agent_id)

        raw_name = event.get("name") or event.get("agent")
        if raw_name is not None and str(raw_name).strip():
            name = str(raw_name).strip()
        elif existing is not None:
            name = str(existing["name"])
        else:
            name = agent_id

        default_role = str(existing["role"]) if existing is not None else "worker"
        role = self._normalize_role(event.get("role"), fallback=default_role)

        default_status = str(existing["status"]) if existing is not None else "idle"
        status = self._normalize_status(event.get("status"), fallback=default_status)

        if "task" in event and event["task"] is not None:
            task = str(event["task"])
        elif existing is not None:
            task = str(existing["task"])
        else:
            task = ""

        _, target_file = self._normalize_target_file(event, existing)

        raw_ts = event.get("timestamp", event.get("updatedAt"))
        try:
            timestamp = float(raw_ts) if raw_ts is not None else time.time()
        except (TypeError, ValueError):
            timestamp = time.time()

        self._agents[agent_id] = {
            "id": agent_id,
            "name": name,
            "role": role,
            "status": status,
            "task": task,
            "targetFile": target_file,
            "updatedAt": timestamp,
        }

        return {
            "type": "agent_update",
            "id": agent_id,
            "name": name,
            "role": role,
            "status": status,
            "task": task,
            "targetFile": target_file,
            "timestamp": timestamp,
        }

    def update_agent(self, event: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(event, dict):
            raise TypeError("event must be a dict")
        with self._lock:
            frame = self._apply_event_unlocked(event)
            if "timestamp" in event and event["timestamp"] is not None:
                sig = self._event_signature(frame)
                self._external_signatures[sig] += 1
            return dict(frame)

    def get_agents(self) -> list[dict[str, Any]]:
        with self._lock:
            # If start() has not consumed an already-present events.jsonl yet,
            # preview current state without advancing self._offset so start() still emits 1-to-1 frames.
            if self._offset == 0 and self._task is None and self.events_path.exists():
                preview_agents = {k: dict(v) for k, v in self._agents.items()}
                try:
                    lines = self.events_path.read_text(encoding="utf-8").splitlines()
                    saved_agents = self._agents
                    try:
                        self._agents = preview_agents
                        for line in lines:
                            stripped = line.strip()
                            if not stripped:
                                continue
                            try:
                                parsed = json.loads(stripped)
                                if isinstance(parsed, dict):
                                    self._apply_event_unlocked(parsed)
                            except (ValueError, json.JSONDecodeError):
                                continue
                        return [dict(agent) for agent in self._agents.values()]
                    finally:
                        self._agents = saved_agents
                except OSError:
                    pass

            return [dict(agent) for agent in self._agents.values()]

    def _read_new_frames_sync(self) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []

        try:
            with open(self.events_path, "rb") as f:
                file_size = os.fstat(f.fileno()).st_size
                if file_size < self._offset:
                    self._offset = 0
                if file_size == self._offset:
                    return []
                f.seek(self._offset)
                chunk = f.read()
        except OSError:
            return []

        if not chunk:
            return []

        parts = chunk.split(b"\n")
        complete_lines = parts[:-1]
        tail = parts[-1]

        parsed_events: list[dict[str, Any]] = []
        bytes_consumed = 0

        for raw_line in complete_lines:
            bytes_consumed += len(raw_line) + 1
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    parsed_events.append(obj)
            except json.JSONDecodeError:
                continue

        if tail:
            tail_text = tail.decode("utf-8", errors="replace").strip()
            if not tail_text:
                # Whitespace-only tail without newline; wait for more bytes
                pass
            else:
                try:
                    obj = json.loads(tail_text)
                    if isinstance(obj, dict):
                        parsed_events.append(obj)
                        bytes_consumed += len(tail)
                except json.JSONDecodeError:
                    # Partial line mid-write; leave offset before tail
                    pass

        frames_to_emit: list[dict[str, Any]] = []
        with self._lock:
            self._offset += bytes_consumed
            for ev in parsed_events:
                try:
                    frame = self._apply_event_unlocked(ev)
                except ValueError:
                    continue

                sig = self._event_signature(frame)
                if self._external_signatures.get(sig, 0) > 0:
                    self._external_signatures[sig] -= 1
                    if self._external_signatures[sig] <= 0:
                        self._external_signatures.pop(sig, None)
                    continue

                frames_to_emit.append(frame)

        return frames_to_emit

    async def _drain_and_emit(self) -> None:
        frames = await asyncio.to_thread(self._read_new_frames_sync)
        if not frames or self.on_event is None:
            return
        for frame in frames:
            res = self.on_event(dict(frame))
            if inspect.isawaitable(res):
                await res

    async def _tail_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await self._drain_and_emit()
            except asyncio.CancelledError:
                break
            except Exception:
                pass

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval_sec)
                break
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return

        self._seed_from_plan()
        stop_event = asyncio.Event()
        self._stop_event = stop_event

        await self._drain_and_emit()
        self._task = asyncio.create_task(self._tail_loop(stop_event))

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()

        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
