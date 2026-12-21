# SPDX-License-Identifier: MIT
"""JSON files, hashes and timestamps, a run's results before setup, and the weight snapshot."""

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
    """The snapshot directory the server loads and the client tokenizes with: the pinned revision's, or without
    one, the one the hub's refs/main names, else the repository's only snapshot."""
    repo = hub / ("models--" + weights["repo"].replace("/", "--"))
    revision = weights.get("revision")
    if revision is None:
        main = repo / "refs" / "main"
        found = sorted(path.name for path in (repo / "snapshots").glob("*") if path.is_dir())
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


DRAFT_PATH, DRAFT_REVISION = "--speculative-draft-model-path", "--speculative-draft-model-revision"


def local_draft(command: list[str], hub: Path) -> list[str]:
    """The command with SGLang's draft model at its pinned revision's snapshot directory in the hub. SGLang reads
    the draft's config once without --speculative-draft-model-revision, which offline needs a refs/main the hub
    may lack; a directory pins the revision without one. A draft named without a revision is left as it is."""
    flags = dict(zip(command, command[1:]))
    repo, revision = flags.get(DRAFT_PATH), flags.get(DRAFT_REVISION)
    if repo is None or revision is None or Path(repo).is_absolute():
        return command
    path = str(snapshot({"repo": repo, "revision": revision}, hub))
    pinned, skip = [], False
    for index, arg in enumerate(command):
        if skip:
            skip = False
        elif arg == DRAFT_REVISION:
            skip = True
        else:
            pinned.append(path if index and command[index - 1] == DRAFT_PATH else arg)
    return pinned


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
