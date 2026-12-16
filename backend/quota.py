from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

DEFAULT_QUOTA: dict[str, Any] = {
    "model": "GEMINI 4 NEON",
    "weeklyUsed": 0,
    "weeklyLimit": 200,
    "hourlyUsed": 0,
    "hourlyLimit": 40,
}

_INT_FIELDS = ("weeklyUsed", "weeklyLimit", "hourlyUsed", "hourlyLimit")
_ALLOWED_FIELDS = ("model", *_INT_FIELDS)


class QuotaManager:
    """Thread-safe quota persistence manager with atomic file replacement."""

    def __init__(self, quota_path: str | Path | None = None) -> None:
        if quota_path is None:
            self.quota_path = Path.home() / ".visualizer" / "quota.json"
        else:
            self.quota_path = Path(quota_path).expanduser().resolve()
        self._lock = threading.Lock()
        with self._lock:
            self._ensure_initialized_unlocked()

    @staticmethod
    def _normalize(raw: dict[str, Any] | None) -> dict[str, Any]:
        normalized: dict[str, Any] = dict(DEFAULT_QUOTA)
        if not isinstance(raw, dict):
            return normalized

        model_val = raw.get("model")
        if model_val is not None:
            model_str = str(model_val).strip()
            if model_str:
                normalized["model"] = model_str

        for key in _INT_FIELDS:
            val = raw.get(key)
            if val is not None:
                try:
                    normalized[key] = max(0, int(val))
                except (TypeError, ValueError):
                    pass

        return normalized

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.quota_path.exists():
            data = dict(DEFAULT_QUOTA)
            self._write_unlocked(data)
            return data

        try:
            raw_text = self.quota_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Quota JSON root must be an object")
            normalized = self._normalize(parsed)
            if any(k not in parsed for k in _ALLOWED_FIELDS):
                self._write_unlocked(normalized)
            return normalized
        except (OSError, ValueError, json.JSONDecodeError):
            data = dict(DEFAULT_QUOTA)
            self._write_unlocked(data)
            return data

    def _write_unlocked(self, data: dict[str, Any]) -> None:
        normalized = self._normalize(data)
        parent = self.quota_path.parent
        parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(
            dir=str(parent),
            prefix=".quota_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(normalized, tmp_file, indent=2)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self.quota_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def _ensure_initialized_unlocked(self) -> None:
        self._read_unlocked()

    def get_quota(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._read_unlocked())

    def update_quota(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self._read_unlocked()
            if isinstance(patch, dict):
                for key in _ALLOWED_FIELDS:
                    if key in patch and patch[key] is not None:
                        current[key] = patch[key]
            updated = self._normalize(current)
            self._write_unlocked(updated)
            return dict(updated)

    def increment_usage(self, count: int = 1) -> dict[str, Any]:
        delta = int(count)
        with self._lock:
            current = self._read_unlocked()
            current["weeklyUsed"] = max(0, int(current["weeklyUsed"]) + delta)
            current["hourlyUsed"] = max(0, int(current["hourlyUsed"]) + delta)
            updated = self._normalize(current)
            self._write_unlocked(updated)
            return dict(updated)
