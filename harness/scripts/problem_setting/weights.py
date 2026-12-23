# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The weights a trusted point names, found and checked where its server reads them.

A point pins its weights by repo and revision. The files of that revision, its manifest (each file's path, size and
git or LFS digest), come from the hub's API (`manifest`), read where the network is (the run's check, off the GPUs).
The pod looks for them under trusted roots, which its workflow mounts and names (a request names no path):

  hub:<dir>   a Hugging Face hub cache: <dir>/models--<org>--<name>/snapshots/<revision>/, each file a link to the
              blob its digest names
  dir:<dir>   downloads to a directory of the repo's name, <dir>/<name> or <dir>/<org>/<name>, which `hf download
              --local-dir` leaves with each file's revision and digest (.cache/huggingface/download/<file>.metadata)

A candidate serves only where every file a server reads is there at its manifest's size and digest, every shard the
safetensors index names included: as its records say ("records"), or as its bytes hash ("content"). `resolve` returns
the first that does, and the evidence of each candidate it looked at, why the others did not.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# the hub's tree API; HF_ENDPOINT names another hub, as huggingface_hub reads it (a mirror)
API = "{endpoint}/api/models/{repo}/tree/{revision}?recursive=true"
# what a server does not read: the repo's documents, license, pictures and evaluation records
UNREAD = re.compile(
    r"(^|/)(\.gitattributes|[^/]*\.md|LICENSE[^/]*|[^/]*\.(png|jpe?g|gif|svg|pdf))$|^\.eval_results/"
)
LEVELS = ("records", "content")


def manifest(repo: str, revision: str, token: str | None = None, tries: int = 6) -> dict:
    """The files of `repo` at `revision` (a full commit), as the hub lists them."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError(f"{repo}: a manifest is of a full commit, not {revision!r}")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    request = urllib.request.Request(API.format(endpoint=endpoint, repo=repo, revision=revision))
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                listed = json.loads(response.read())
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == tries - 1:
                raise
            wait = json.loads(error.read() or b"{}").get("retryAfter", 15)
            time.sleep(min(float(wait), 120) + 1)
    files = [
        {"path": f["path"], "size": f["size"], "oid": f["oid"], "sha256": (f.get("lfs") or {}).get("oid")}
        for f in listed
        if f.get("type") == "file"
    ]
    return {"repo": repo, "revision": revision, "files": sorted(files, key=lambda f: f["path"])}


def digest(path: Path, entry: dict) -> str:
    """The file's digest as the manifest gives it: an LFS file's sha256, another's git blob id."""
    h = hashlib.sha256() if entry["sha256"] else hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as data:
        while chunk := data.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def candidates(roots: list[str], repo: str, revision: str) -> list[tuple[str, Path]]:
    org, name = repo.split("/", 1) if "/" in repo else ("", repo)
    out = []
    for root in roots:
        kind, _, path = root.partition(":")
        if kind == "hub":
            out.append((kind, Path(path) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision))
        elif kind == "dir":
            out += [(kind, Path(path) / name)] + ([(kind, Path(path) / org / name)] if org else [])
        else:
            raise ValueError(f"a weights root is hub:<dir> or dir:<dir>, not {root!r}")
    return out


def recorded(kind: str, where: Path, entry: dict) -> tuple[str | None, str | None]:
    """The revision and digest the candidate records for a file (a hub snapshot's revision is its directory's)."""
    if kind == "hub":
        target = where / entry["path"]
        return where.name, Path(os.readlink(target)).name if target.is_symlink() else None
    meta = where / ".cache" / "huggingface" / "download" / f"{entry['path']}.metadata"
    try:
        lines = meta.read_text().splitlines()
    except OSError:
        return None, None
    return (lines[0].strip() if lines else None), (lines[1].strip() if len(lines) > 1 else None)


def check(kind: str, where: Path, m: dict, level: str, readers: int = 16) -> dict:
    """A candidate against the manifest: its problems, none where it serves."""
    needed = [f for f in m["files"] if not UNREAD.search(f["path"])]
    out = {"kind": kind, "path": str(where), "problems": []}
    if not where.is_dir():
        if kind == "hub" and where.parent.is_dir():
            held = sorted(p.name for p in where.parent.iterdir())
            out["problems"].append(f"no snapshot of {m['revision']}; the cache holds {held}")
        else:
            out["problems"].append("absent")
        return out
    # what the candidate records of a file decides at "records"; at "content" its bytes do, the records noted
    problems, notes = out["problems"], []
    for f in needed:
        path = where / f["path"]
        if not path.is_file():
            problems.append(f"{f['path']}: missing")
            continue
        if path.stat().st_size != f["size"]:
            problems.append(f"{f['path']}: {path.stat().st_size} bytes, not {f['size']}")
        revision, held = recorded(kind, where, f)
        if revision != m["revision"]:
            notes.append(f"{f['path']}: recorded at revision {revision}")
        if held != (f["sha256"] or f["oid"]):
            notes.append(f"{f['path']}: recorded digest {held}")
    if level == "records":
        problems += notes
    elif notes:
        out["records"] = notes[:20] + ([f"and {len(notes) - 20} more"] if len(notes) > 20 else [])
    index = where / "model.safetensors.index.json"
    shards = sorted(f["path"] for f in needed if f["path"].endswith(".safetensors"))
    if index.is_file():
        named = set(json.loads(index.read_text())["weight_map"].values())
        if named != set(shards):
            problems.append(
                f"the index names shards the manifest lacks {sorted(named - set(shards))[:5]} and lacks "
                f"{sorted(set(shards) - named)[:5]}"
            )
    out |= {"files": len(needed), "shards": len(shards), "bytes": sum(f["size"] for f in needed)}
    if problems or level != "content":
        return out
    began = time.monotonic()
    with ThreadPoolExecutor(readers) as pool:
        found = list(pool.map(lambda f: digest(where / f["path"], f), needed))
    problems += [
        f"{f['path']}: content hashes to {d}" for f, d in zip(needed, found) if d != (f["sha256"] or f["oid"])
    ]
    out["hashed_s"] = round(time.monotonic() - began)
    return out


def resolve(roots: list[str], m: dict, level: str = "content") -> tuple[Path | None, dict]:
    """The first candidate under `roots` that serves the manifest's files, checked to `level`, and the evidence."""
    if level not in LEVELS:
        raise ValueError(f"a check is one of {LEVELS}, not {level!r}")
    text = json.dumps(m, sort_keys=True).encode()
    evidence = {
        "repo": m["repo"],
        "revision": m["revision"],
        "manifest_sha256": hashlib.sha256(text).hexdigest(),
        "roots": roots,
        "verified": None,
        "path": None,
        "candidates": [],
    }
    for kind, where in candidates(roots, m["repo"], m["revision"]):
        seen = check(kind, where, m, level)
        many = seen["problems"]
        evidence["candidates"].append(
            seen | {"problems": many[:20] + ([f"and {len(many) - 20} more"] if len(many) > 20 else [])}
        )
        if not seen["problems"]:
            evidence |= {"verified": level, "path": str(where)}
            return where, evidence
    return None, evidence
