# SPDX-License-Identifier: MIT
"""JSON files, hashes and timestamps, a run's results before setup, and the pinned weight snapshot."""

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


def snapshot(weights: dict, hub: Path) -> Path:
    """The snapshot directory of the pinned revision; the server loads it and the client tokenizes with it."""
    path = hub / ("models--" + weights["repo"].replace("/", "--")) / "snapshots" / weights["revision"]
    if not path.is_dir():
        raise RuntimeError(f"model snapshot {path} not found; prefill the HF hub cache")
    return path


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
