# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""JSON files, hashes and timestamps, a run's results before setup, the weight snapshot and the servers' hub."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import uuid
from pathlib import Path


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def write_json(path: str | Path, value) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return path


def sha256_json(value) -> str:
    """Hash canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def begin_attempt(out: Path, results: dict) -> str:
    """Replace any earlier results with ``results`` and a new attempt before setup, so a crash cannot leave
    them standing; returns the attempt ID."""
    attempt = uuid.uuid4().hex
    write_json(out / "results.json", {**results, "run": {"attempt_id": attempt, "completed": False}})
    return attempt


def snapshot_revisions(repo: Path) -> list[str]:
    """The revisions a hub repository holds a snapshot of."""
    return sorted(path.name for path in (repo / "snapshots").glob("*") if path.is_dir())


def snapshot(weights: dict, hub: Path) -> Path:
    """The snapshot directory the server loads and the client tokenizes with: the pinned revision's, or without
    one, the one the hub's refs/main names, else the repository's only snapshot."""
    repo = hub / ("models--" + weights["repo"].replace("/", "--"))
    revision = weights.get("revision")
    if revision is None:
        main = repo / "refs" / "main"
        found = snapshot_revisions(repo)
        if main.is_file():
            revision = main.read_text().strip()
        elif len(found) == 1:
            revision = found[0]
        else:
            raise RuntimeError(
                f"{repo} holds {len(found)} snapshots and no refs/main; prefill the HF hub cache with one"
            )
    path = repo / "snapshots" / revision
    if not path.is_dir():
        raise RuntimeError(f"model snapshot {path} not found; prefill the HF hub cache")
    return path


def hub_view(hub: Path, into: Path) -> Path:
    """``hub`` as the servers read it, built again in ``into``: links to its entries, except that a model
    repository with no refs/main and a single snapshot gets a refs/main that names the snapshot. Offline,
    huggingface_hub resolves a repository named without a revision only through refs/main: the frameworks name
    draft models that way (SGLang checks a draft's config without its pinned revision), and Crusoe's shared
    cache /mnt/hf_cache writes no refs."""
    hub = hub.resolve()
    if into.is_symlink() or into.is_file():
        into.unlink()
    elif into.is_dir():
        shutil.rmtree(into)
    into.mkdir(parents=True)
    for entry in sorted(hub.iterdir()):
        found = snapshot_revisions(entry) if entry.name.startswith("models--") else []
        if len(found) != 1 or (entry / "refs" / "main").is_file():
            (into / entry.name).symlink_to(entry)
            continue
        repo = into / entry.name
        repo.mkdir()
        for part in entry.iterdir():
            if part.name != "refs":
                (repo / part.name).symlink_to(part)
        if (entry / "refs").is_dir():
            shutil.copytree(entry / "refs", repo / "refs")
        (repo / "refs").mkdir(exist_ok=True)
        (repo / "refs" / "main").write_text(found[0])
    return into


def cleanup_run_dirs(root: Path, args: argparse.Namespace) -> bool:
    """Remove the run's temporary work/ and cache/ under ``root``, unless given or holding a given one."""
    ok = True
    persistent = [Path(value).resolve() for value in (args.work, args.cache) if value is not None]
    for name in ("work", "cache"):
        if getattr(args, name) is not None:
            continue
        path = root / name
        if any(value == path or path in value.parents for value in persistent):
            continue
        try:
            if path.is_symlink():
                path.unlink()
            elif path.exists():
                shutil.rmtree(path)
        except OSError as error:
            ok = False
            print(f"ERROR: unable to remove temporary directory {path}: {error}", file=sys.stderr)
    return ok
