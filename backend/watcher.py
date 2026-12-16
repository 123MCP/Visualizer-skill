"""Debounced filesystem watcher with real unified diff extraction."""

from __future__ import annotations

import asyncio
import difflib
import inspect
import os
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from watchdog.events import FileMovedEvent, FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from backend.project_scanner import (
    IGNORED_DIRS,
    is_ignored_path,
    map_path_to_zone_and_space,
    normalize_rel_path,
)

_MAX_CACHE_FILE_BYTES = 512 * 1024  # 512 KiB per cached text file
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _count_diff_lines(diff_text: str) -> tuple[int, int]:
    """Count exact linesAdded and linesRemoved from unified diff text."""
    added = 0
    removed = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _build_unified_diff(
    rel_path: str,
    old_text: str,
    new_text: str,
    event_type: str,
) -> str:
    """Compute unified diff via difflib."""
    old_lines = [] if event_type == "file_added" else old_text.splitlines()
    new_lines = [] if event_type == "file_removed" else new_text.splitlines()
    from_file = "/dev/null" if event_type == "file_added" else f"a/{rel_path}"
    to_file = "/dev/null" if event_type == "file_removed" else f"b/{rel_path}"

    diff_iter = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=from_file,
        tofile=to_file,
        lineterm="",
    )
    return "\n".join(diff_iter)


class _WatchdogHandler(FileSystemEventHandler):
    """Forwards watchdog filesystem events to WorkspaceWatcher."""

    def __init__(self, watcher: WorkspaceWatcher) -> None:
        super().__init__()
        self._watcher = watcher

    def on_any_event(self, event: FileSystemEvent) -> None:
        if isinstance(event, FileMovedEvent):
            if event.is_directory:
                self._watcher.handle_dir_deleted(event.src_path)
                return
            self._watcher.handle_raw_path(event.src_path)
            self._watcher.handle_raw_path(event.dest_path)
            return

        if event.is_directory:
            if event.event_type == "deleted":
                self._watcher.handle_dir_deleted(event.src_path)
            return

        if event.event_type in ("created", "modified", "deleted"):
            self._watcher.handle_raw_path(event.src_path)


class WorkspaceWatcher:
    """Watch workspace files with debouncing and unified diff generation."""

    def __init__(
        self,
        workspace_path: str | Path,
        loop: asyncio.AbstractEventLoop | Callable[[dict[str, Any]], Any] | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        debounce_sec: float = 0.15,
    ) -> None:
        if callable(loop) and on_event is None:
            on_event = loop
            loop = None

        if on_event is None:
            raise ValueError("on_event callback is required")

        self.workspace_path = Path(workspace_path).resolve()
        self.loop: asyncio.AbstractEventLoop | None = loop
        self.on_event = on_event
        self.debounce_sec = float(debounce_sec)

        self._lock = threading.Lock()
        self._timers: dict[str, threading.Timer] = {}
        self._known_files: set[str] = set()
        self._file_cache: dict[str, str] = {}
        self._observer: Any = None
        self._running = False
        self._is_git_repo = self._detect_git_repo()

        self._seed_initial_cache()

    def _detect_git_repo(self) -> bool:
        if not self.workspace_path.exists():
            return False
        if (self.workspace_path / ".git").exists():
            return True
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(self.workspace_path),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
                creationflags=_CREATE_NO_WINDOW,
            )
            return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
        except (OSError, subprocess.SubprocessError):
            return False

    def _read_file_text(self, full_path: Path) -> tuple[bool, str]:
        """Return (is_binary, decoded_text), retrying once for transient Windows locks."""
        raw = b""
        for attempt in range(2):
            try:
                with full_path.open("rb") as fh:
                    raw = fh.read(_MAX_CACHE_FILE_BYTES + 1)
                break
            except PermissionError:
                if attempt == 0:
                    time.sleep(0.025)
                else:
                    return False, ""
            except OSError:
                return False, ""

        if b"\x00" in raw[:8192]:
            return True, ""
        if len(raw) > _MAX_CACHE_FILE_BYTES:
            raw = raw[:_MAX_CACHE_FILE_BYTES]
        return False, raw.decode("utf-8", errors="replace")

    def _seed_initial_cache(self) -> None:
        if not self.workspace_path.is_dir():
            return
        for dirpath, dirnames, filenames in os.walk(self.workspace_path, topdown=True):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            rel_dir_path = Path(dirpath).relative_to(self.workspace_path)
            rel_dir = "" if rel_dir_path == Path(".") else rel_dir_path.as_posix()

            for filename in filenames:
                if filename in IGNORED_DIRS:
                    continue
                rel_file = normalize_rel_path(f"{rel_dir}/{filename}" if rel_dir else filename)
                if not rel_file or is_ignored_path(rel_file):
                    continue

                full_file = Path(dirpath) / filename
                self._known_files.add(rel_file)
                try:
                    if full_file.stat().st_size <= _MAX_CACHE_FILE_BYTES:
                        is_binary, text = self._read_file_text(full_file)
                        if not is_binary:
                            self._file_cache[rel_file] = text
                except OSError:
                    continue

    def _to_rel_path(self, raw_path: str | bytes | os.PathLike[Any]) -> str | None:
        raw_str = os.fsdecode(raw_path)
        try:
            rel = Path(raw_str).resolve().relative_to(self.workspace_path)
        except ValueError:
            return None
        norm = normalize_rel_path(rel.as_posix())
        if not norm or is_ignored_path(norm):
            return None
        return norm

    def handle_raw_path(self, raw_path: str | bytes | os.PathLike[Any]) -> None:
        rel_path = self._to_rel_path(raw_path)
        if rel_path is None:
            return
        self._schedule(rel_path)

    def handle_dir_deleted(self, raw_dir_path: str | bytes | os.PathLike[Any]) -> None:
        rel_dir = self._to_rel_path(raw_dir_path)
        if rel_dir is None:
            return
        prefix = f"{rel_dir}/"
        with self._lock:
            affected = [p for p in self._known_files if p.startswith(prefix)]
        for rel_path in affected:
            self._schedule(rel_path)

    def _schedule(self, rel_path: str) -> None:
        with self._lock:
            if not self._running:
                return
            existing = self._timers.pop(rel_path, None)
            if existing is not None:
                existing.cancel()
            timer = threading.Timer(self.debounce_sec, self._flush_path, args=(rel_path,))
            timer.daemon = True
            self._timers[rel_path] = timer
            timer.start()

    def _git_diff(self, rel_path: str) -> str:
        if not self._is_git_repo:
            return ""
        for cmd in (
            ["git", "diff", "--no-color", "--unified=3", "HEAD", "--", rel_path],
            ["git", "diff", "--no-color", "--unified=3", "--", rel_path],
        ):
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.workspace_path),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=3.0,
                    check=False,
                    creationflags=_CREATE_NO_WINDOW,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return proc.stdout.rstrip("\r\n")
            except (OSError, subprocess.SubprocessError):
                return ""
        return ""

    def _flush_path(self, rel_path: str) -> None:
        with self._lock:
            self._timers.pop(rel_path, None)
            if not self._running:
                return
            was_known = rel_path in self._known_files
            old_text = self._file_cache.get(rel_path, "")

        full_path = self.workspace_path / rel_path
        exists = full_path.is_file()

        if exists:
            event_type = "file_modified" if was_known else "file_added"
            is_binary, new_text = self._read_file_text(full_path)
        else:
            if not was_known:
                return
            event_type = "file_removed"
            is_binary = False
            new_text = ""

        if is_binary:
            diff_text = f"Binary file {rel_path} changed"
            lines_added, lines_removed = 0, 0
        else:
            diff_text = ""
            if self._is_git_repo and event_type != "file_added":
                diff_text = self._git_diff(rel_path)
            if not diff_text:
                diff_text = _build_unified_diff(rel_path, old_text, new_text, event_type)
            lines_added, lines_removed = _count_diff_lines(diff_text)

        with self._lock:
            if not self._running:
                return
            if event_type in ("file_added", "file_modified"):
                self._known_files.add(rel_path)
                if not is_binary:
                    self._file_cache[rel_path] = new_text
            else:
                self._known_files.discard(rel_path)
                self._file_cache.pop(rel_path, None)

        zone, space_id = map_path_to_zone_and_space(rel_path)
        payload: dict[str, Any] = {
            "type": event_type,
            "path": rel_path,
            "spaceId": space_id,
            "zone": zone,
            "diff": diff_text,
            "linesAdded": lines_added,
            "linesRemoved": lines_removed,
            "timestamp": time.time(),
        }
        self._dispatch(payload)

    def _dispatch(self, payload: dict[str, Any]) -> None:
        loop = self.loop
        if loop is not None and not loop.is_closed() and loop.is_running():
            if inspect.iscoroutinefunction(self.on_event):
                asyncio.run_coroutine_threadsafe(self.on_event(payload), loop)
            else:
                def _invoke() -> None:
                    result = self.on_event(payload)
                    if inspect.isawaitable(result):
                        asyncio.ensure_future(result)

                loop.call_soon_threadsafe(_invoke)
        else:
            result = self.on_event(payload)
            if inspect.isawaitable(result):
                if loop is not None and not loop.is_closed():
                    loop.run_until_complete(result)
                else:
                    asyncio.run(result)

    def start(self) -> None:
        """Start watching workspace_path recursively."""
        with self._lock:
            if self._running:
                return
            self._running = True
            observer = Observer(timeout=0.05)
            observer.daemon = True
            observer.schedule(_WatchdogHandler(self), str(self.workspace_path), recursive=True)
            self._observer = observer
        observer.start()

    def stop(self) -> None:
        """Cancel pending debounce timers and stop watchdog observer."""
        with self._lock:
            self._running = False
            timers = list(self._timers.values())
            self._timers.clear()
            observer = self._observer
            self._observer = None

        for timer in timers:
            timer.cancel()

        if observer is not None:
            observer.stop()
            observer.join(timeout=3.0)
