from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import inspect
import os
from pathlib import Path
import threading
import time
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

WATCHED_TOOLS: frozenset[str] = frozenset(
    {
        "python",
        "pytest",
        "quarto",
        "node",
        "npm",
        "vite",
        "uvicorn",
        "git",
    }
)

_EXITED_RETENTION_SEC = 30.0
_MAX_EXITED_PROCESSES = 25


class ProcessTelemetry:
    """Non-blocking psutil process poller scoped to a watched workspace."""

    def __init__(
        self,
        workspace_path: str | Path,
        on_update: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None,
        interval_sec: float = 1.5,
    ) -> None:
        self.workspace_path = Path(workspace_path).expanduser().resolve()
        self.on_update = on_update
        self.interval_sec = max(0.1, float(interval_sec))

        raw_ws = os.path.normcase(os.path.normpath(str(self.workspace_path)))
        self._ws_norm = raw_ws
        self._ws_prefix = raw_ws if raw_ws.endswith(os.sep) else raw_ws + os.sep
        self._ws_slash = raw_ws.replace("\\", "/").rstrip("/")

        self._lock = threading.Lock()
        self._active: dict[int, dict[str, Any]] = {}
        self._active_handles: dict[int, Any] = {}
        self._exited: dict[int, tuple[dict[str, Any], float]] = {}
        self._processes: list[dict[str, Any]] = []
        self._last_emitted_empty = True

        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    @staticmethod
    def _clean_stem(token: str) -> str:
        base = os.path.basename(token.strip().strip('"').strip("'")).lower()
        for ext in (".exe", ".cmd", ".bat", ".ps1", ".py", ".js", ".mjs", ".cjs"):
            if base.endswith(ext):
                base = base[: -len(ext)]
                break
        return base

    def _match_tool_name(self, raw_name: str, cmdline: list[str]) -> str | None:
        name_stem = self._clean_stem(raw_name)
        matched_primary: str | None = None
        if name_stem in WATCHED_TOOLS:
            matched_primary = name_stem
        elif name_stem.startswith("python"):
            matched_primary = "python"

        # Prefer specific sub-tool (e.g. pytest, uvicorn, vite, npm, quarto) when invoked via python/node/cmd
        for token in cmdline:
            stem = self._clean_stem(token)
            if stem in WATCHED_TOOLS and stem not in ("python", "node"):
                return stem
            if matched_primary is None:
                if stem in WATCHED_TOOLS:
                    matched_primary = stem
                elif stem.startswith("python"):
                    matched_primary = "python"

        return matched_primary

    def _references_workspace(self, cwd: str | None, cmdline: list[str]) -> bool:
        if cwd:
            norm_cwd = os.path.normcase(os.path.normpath(cwd))
            if norm_cwd == self._ws_norm or norm_cwd.startswith(self._ws_prefix):
                return True

        if cmdline:
            joined = " ".join(cmdline)
            norm_cmd = os.path.normcase(joined)
            if self._ws_norm in norm_cmd:
                return True
            if self._ws_slash and self._ws_slash in norm_cmd.replace("\\", "/"):
                return True

        return False

    def _poll_once(self) -> list[dict[str, Any]]:
        now = time.time()
        current_running: dict[int, dict[str, Any]] = {}
        current_handles: dict[int, Any] = {}

        if psutil is not None:
            my_pid = os.getpid()
            try:
                proc_iter = psutil.process_iter(
                    attrs=["pid", "name", "cmdline", "create_time"],
                    ad_value=None,
                )
            except Exception:
                proc_iter = iter(())

            for proc in proc_iter:
                try:
                    info = proc.info
                    pid = info.get("pid")
                    if not isinstance(pid, int) or pid == my_pid:
                        continue

                    raw_name = str(info.get("name") or "")
                    raw_cmdline = info.get("cmdline")
                    cmdline: list[str] = (
                        [str(part) for part in raw_cmdline if part is not None]
                        if isinstance(raw_cmdline, (list, tuple))
                        else []
                    )

                    tool_name = self._match_tool_name(raw_name, cmdline)
                    if tool_name is None:
                        continue

                    cwd: str | None = None
                    try:
                        cwd = proc.cwd()
                    except (psutil.Error, OSError):
                        cwd = None

                    if not self._references_workspace(cwd, cmdline):
                        continue

                    create_time = info.get("create_time")
                    elapsed = (
                        max(0.0, now - float(create_time))
                        if isinstance(create_time, (int, float)) and create_time > 0
                        else 0.0
                    )
                    cmd_str = " ".join(cmdline).strip() if cmdline else (raw_name or tool_name)
                    display_name = raw_name or tool_name

                    current_running[pid] = {
                        "pid": int(pid),
                        "name": str(display_name),
                        "cmd": str(cmd_str),
                        "elapsedSec": round(float(elapsed), 2),
                        "status": "running",
                    }
                    current_handles[pid] = proc
                except (psutil.Error, OSError, ValueError, TypeError):
                    continue

        with self._lock:
            # Move previously active processes that disappeared into exited state
            for prev_pid, prev_entry in self._active.items():
                if prev_pid not in current_running:
                    exited_entry = {
                        "pid": int(prev_entry["pid"]),
                        "name": str(prev_entry["name"]),
                        "cmd": str(prev_entry["cmd"]),
                        "elapsedSec": float(prev_entry["elapsedSec"]),
                        "status": "exited",
                    }
                    handle = self._active_handles.get(prev_pid)
                    if handle is not None:
                        try:
                            code = handle.wait(timeout=0)
                            if isinstance(code, int): exited_entry["exitCode"] = code
                        except Exception:
                            pass
                    self._exited[prev_pid] = (exited_entry, now)

            # Remove exited entries if PID was reused or retention expired
            expired_pids = [
                pid
                for pid, (_, exited_at) in self._exited.items()
                if pid in current_running or (now - exited_at) > _EXITED_RETENTION_SEC
            ]
            for pid in expired_pids:
                self._exited.pop(pid, None)

            # Cap exited buffer size (keep most recent)
            if len(self._exited) > _MAX_EXITED_PROCESSES:
                sorted_exited = sorted(
                    self._exited.items(),
                    key=lambda item: item[1][1],
                    reverse=True,
                )[:_MAX_EXITED_PROCESSES]
                self._exited = dict(sorted_exited)

            self._active = current_running
            self._active_handles = current_handles

            combined: list[dict[str, Any]] = [
                dict(entry)
                for _, entry in sorted(self._active.items(), key=lambda item: item[0])
            ]
            combined.extend(
                dict(entry)
                for _, (entry, _) in sorted(
                    self._exited.items(),
                    key=lambda item: item[1][1],
                    reverse=True,
                )
            )
            self._processes = combined
            return [dict(item) for item in combined]

    def get_processes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._processes]

    async def _emit(self, processes: list[dict[str, Any]]) -> None:
        if self.on_update is None:
            return
        is_empty = len(processes) == 0
        if is_empty and self._last_emitted_empty:
            return
        self._last_emitted_empty = is_empty
        res = self.on_update(processes)
        if inspect.isawaitable(res):
            await res

    async def _run_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_sec)
                break
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break

            if stop_event.is_set():
                break

            try:
                snapshot = await asyncio.to_thread(self._poll_once)
                await self._emit(snapshot)
            except asyncio.CancelledError:
                break
            except Exception:
                continue

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return

        stop_event = asyncio.Event()
        self._stop_event = stop_event

        initial = await asyncio.to_thread(self._poll_once)
        self._last_emitted_empty = len(initial) == 0
        if initial and self.on_update is not None:
            res = self.on_update(initial)
            if inspect.isawaitable(res):
                await res

        self._task = asyncio.create_task(self._run_loop(stop_event))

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
