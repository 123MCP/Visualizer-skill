"""Workspace scanner, stack fingerprinter, and deterministic 4-zone mapper."""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path
from typing import Any

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "dist",
        "build",
        ".next",
        ".pytest_cache",
        ".visualizer",
    }
)

ZONES: tuple[str, str, str, str] = (
    "medulla",
    "cervical_clavicle",
    "thoracic",
    "cauda_equina",
)

_SEMANTIC_ZONE_MAP: dict[str, str] = {
    # Medulla: brainstem / root configuration / contracts / core schemas
    "root": "medulla",
    "config": "medulla",
    "configs": "medulla",
    "contracts": "medulla",
    "core": "medulla",
    "kernel": "medulla",
    "schema": "medulla",
    "schemas": "medulla",
    "spec": "medulla",
    "specs": "medulla",
    "protocol": "medulla",
    "protocols": "medulla",
    # Cervical & Clavicle: upper spine / frontend / UI / CLI / static interfaces
    "frontend": "cervical_clavicle",
    "ui": "cervical_clavicle",
    "web": "cervical_clavicle",
    "client": "cervical_clavicle",
    "app": "cervical_clavicle",
    "apps": "cervical_clavicle",
    "components": "cervical_clavicle",
    "views": "cervical_clavicle",
    "pages": "cervical_clavicle",
    "public": "cervical_clavicle",
    "static": "cervical_clavicle",
    "assets": "cervical_clavicle",
    "styles": "cervical_clavicle",
    "cli": "cervical_clavicle",
    "cmd": "cervical_clavicle",
    # Thoracic: mid-spine / main engine / backend / services / source modules
    "backend": "thoracic",
    "src": "thoracic",
    "lib": "thoracic",
    "libs": "thoracic",
    "server": "thoracic",
    "service": "thoracic",
    "services": "thoracic",
    "api": "thoracic",
    "engine": "thoracic",
    "pkg": "thoracic",
    "packages": "thoracic",
    "internal": "thoracic",
    "modules": "thoracic",
    "workers": "thoracic",
    "agents": "thoracic",
    "models": "thoracic",
    # Cauda Equina: lower nerve bundle / tests / scripts / data / docs / tooling
    "tests": "cauda_equina",
    "test": "cauda_equina",
    "__tests__": "cauda_equina",
    "e2e": "cauda_equina",
    "scripts": "cauda_equina",
    "tools": "cauda_equina",
    "tooling": "cauda_equina",
    "data": "cauda_equina",
    "datasets": "cauda_equina",
    "docs": "cauda_equina",
    "doc": "cauda_equina",
    "documentation": "cauda_equina",
    "benchmarks": "cauda_equina",
    "bench": "cauda_equina",
    "examples": "cauda_equina",
    "notebooks": "cauda_equina",
    "migrations": "cauda_equina",
    "reports": "cauda_equina",
}


def normalize_rel_path(rel_path: str | Path) -> str:
    """Normalize a workspace-relative path to clean POSIX slashes."""
    raw = str(rel_path).replace("\\", "/").strip()
    while raw.startswith("./"):
        raw = raw[2:]
    raw = raw.lstrip("/")
    parts = [p for p in raw.split("/") if p and p != "."]
    return "/".join(parts)


def is_ignored_path(rel_path: str | Path) -> bool:
    """Return True if any segment of rel_path belongs to IGNORED_DIRS."""
    norm = normalize_rel_path(rel_path)
    if not norm:
        return False
    parts = norm.split("/")
    return any(part in IGNORED_DIRS or part == ".." for part in parts)


def map_path_to_zone_and_space(rel_path: str) -> tuple[str, str]:
    """Deterministically map a relative path to (zone, space_id)."""
    norm = normalize_rel_path(rel_path)
    parts = norm.split("/") if norm else []
    space_id = "root" if len(parts) <= 1 else parts[0]

    key = space_id.lower()
    zone = _SEMANTIC_ZONE_MAP.get(key)
    if zone is None:
        zone = ZONES[zlib.crc32(key.encode("utf-8")) % len(ZONES)]
    return zone, space_id


def _read_text_head(path: Path, max_bytes: int = 65536) -> str:
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes)
        return raw.decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _fingerprint_stack(root: Path, rel_paths: list[str]) -> list[str]:
    """Auto-fingerprint workspace technology stack into ordered stackTags."""
    tags: list[str] = []
    seen: set[str] = set()

    def add_tag(tag: str) -> None:
        if tag not in seen:
            seen.add(tag)
            tags.append(tag)

    basenames: dict[str, list[Path]] = {}
    extensions: set[str] = set()

    for rel in rel_paths:
        p = Path(rel)
        name = p.name
        basenames.setdefault(name, []).append(root / rel)
        if p.suffix:
            extensions.add(p.suffix.lower())

    # Python manifests
    py_manifests = ("pyproject.toml", "requirements.txt", "setup.py", "setup.cfg", "Pipfile")
    if any(m in basenames for m in py_manifests):
        add_tag("python")
        for m in ("pyproject.toml", "requirements.txt"):
            for full_p in basenames.get(m, ()):
                content = _read_text_head(full_p).lower()
                if "fastapi" in content:
                    add_tag("fastapi")
                if "django" in content:
                    add_tag("django")
                if "flask" in content:
                    add_tag("flask")
                if "pytest" in content:
                    add_tag("pytest")

    # Node / JavaScript / TypeScript manifests
    if "package.json" in basenames:
        add_tag("node")
        for pkg_path in basenames["package.json"]:
            try:
                pkg_data = json.loads(_read_text_head(pkg_path))
            except json.JSONDecodeError:
                pkg_data = {}
            if isinstance(pkg_data, dict):
                deps: dict[str, Any] = {}
                for section in ("dependencies", "devDependencies", "peerDependencies"):
                    sec_val = pkg_data.get(section)
                    if isinstance(sec_val, dict):
                        deps.update(sec_val)
                if "typescript" in deps:
                    add_tag("typescript")
                if "react" in deps:
                    add_tag("react")
                if "next" in deps:
                    add_tag("nextjs")
                if "vue" in deps:
                    add_tag("vue")
                if "svelte" in deps:
                    add_tag("svelte")
                if "vite" in deps:
                    add_tag("vite")
                if "three" in deps:
                    add_tag("threejs")

    if "tsconfig.json" in basenames:
        add_tag("typescript")

    if any(v in basenames for v in ("vite.config.ts", "vite.config.js", "vite.config.mjs")):
        add_tag("vite")

    # Quarto
    if "_quarto.yml" in basenames or "_quarto.yaml" in basenames:
        add_tag("quarto")

    # Rust
    if "Cargo.toml" in basenames:
        add_tag("rust")

    # Go
    if "go.mod" in basenames:
        add_tag("go")

    # Docker
    if any(
        d in basenames
        for d in ("Dockerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")
    ):
        add_tag("docker")

    # C/C++, Java, Ruby, PHP, R, Julia
    if "CMakeLists.txt" in basenames:
        add_tag("cpp")
    if any(j in basenames for j in ("pom.xml", "build.gradle", "build.gradle.kts")):
        add_tag("java")
    if "Gemfile" in basenames:
        add_tag("ruby")
    if "composer.json" in basenames:
        add_tag("php")
    if "renv.lock" in basenames or "DESCRIPTION" in basenames or ".rproj" in extensions:
        add_tag("r")
    if "JuliaProject.toml" in basenames:
        add_tag("julia")

    # Extension fallbacks
    if ".py" in extensions:
        add_tag("python")
    if ".ts" in extensions or ".tsx" in extensions:
        add_tag("typescript")
    if ".js" in extensions or ".jsx" in extensions or ".mjs" in extensions:
        add_tag("javascript")
    if ".qmd" in extensions:
        add_tag("quarto")
    if ".rs" in extensions:
        add_tag("rust")
    if ".go" in extensions:
        add_tag("go")
    if ".r" in extensions or ".rmd" in extensions:
        add_tag("r")
    if ".ipynb" in extensions:
        add_tag("jupyter")

    return tags


def scan_workspace(workspace_path: str | Path) -> dict[str, Any]:
    """Scan workspace and return snapshot metadata matching contracts/schema.json."""
    root = Path(workspace_path).resolve()
    workspace_name = root.name or str(root)

    files: list[dict[str, Any]] = []
    rel_paths: list[str] = []
    space_file_counts: dict[str, int] = {}
    space_dir_counts: dict[str, int] = {}
    space_zones: dict[str, str] = {}

    if root.exists() and root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root, topdown=True):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            filenames.sort()

            rel_dir_path = Path(dirpath).relative_to(root)
            rel_dir_str = "" if rel_dir_path == Path(".") else rel_dir_path.as_posix()

            if rel_dir_str:
                dir_zone, dir_space = map_path_to_zone_and_space(f"{rel_dir_str}/_")
                space_zones.setdefault(dir_space, dir_zone)
                space_file_counts.setdefault(dir_space, 0)
                space_dir_counts[dir_space] = space_dir_counts.get(dir_space, 0) + 1

            for filename in filenames:
                if filename in IGNORED_DIRS:
                    continue
                rel_file = normalize_rel_path(f"{rel_dir_str}/{filename}" if rel_dir_str else filename)
                if not rel_file or is_ignored_path(rel_file):
                    continue

                full_file = Path(dirpath) / filename
                try:
                    size = int(full_file.stat().st_size)
                except OSError:
                    continue

                zone, space_id = map_path_to_zone_and_space(rel_file)
                space_zones.setdefault(space_id, zone)
                space_file_counts[space_id] = space_file_counts.get(space_id, 0) + 1

                rel_paths.append(rel_file)
                files.append(
                    {
                        "path": rel_file,
                        "spaceId": space_id,
                        "size": size,
                        "zone": zone,
                        "status": "stable",
                    }
                )

    spaces: list[dict[str, Any]] = []
    for space_id in sorted(space_zones.keys(), key=lambda s: (0 if s == "root" else 1, s)):
        f_count = space_file_counts.get(space_id, 0)
        if f_count < 1:
            continue
        d_count = space_dir_counts.get(space_id, 0)
        node_count = f_count + d_count
        spaces.append(
            {
                "id": space_id,
                "name": space_id,
                "fileCount": f_count,
                "nodeCount": node_count,
                "zone": space_zones[space_id],
            }
        )

    stack_tags = _fingerprint_stack(root, rel_paths)

    return {
        "workspaceName": workspace_name,
        "workspacePath": str(root),
        "stackTags": stack_tags,
        "spaces": spaces,
        "files": files,
    }
