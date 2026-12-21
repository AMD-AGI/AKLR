# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Finding a point's weights under trusted roots and checking them against the revision's manifest, CPU only."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from problem_setting import weights

REVISION, OTHER = "a" * 40, "b" * 40
FILES = {
    "config.json": b'{"model_type": "toy"}',
    "model.safetensors.index.json": json.dumps(
        {"weight_map": {"x": "model-00001-of-00002.safetensors", "y": "model-00002-of-00002.safetensors"}}
    ).encode(),
    "model-00001-of-00002.safetensors": b"\1" * 64,
    "model-00002-of-00002.safetensors": b"\2" * 64,
    "README.md": b"# toy",
}
LFS = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"}


def oid(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def manifest(files: dict = FILES) -> dict:
    return {
        "repo": "org/toy",
        "revision": REVISION,
        "files": [
            {
                "path": p,
                "size": len(d),
                "oid": oid(d),
                "sha256": hashlib.sha256(d).hexdigest() if p in LFS else None,
            }
            for p, d in sorted(files.items())
        ],
    }


def local_dir(
    root: Path, name: str, files: dict = FILES, revision: str = REVISION, records: dict = FILES
) -> Path:
    """A `--local-dir` download: the files and, for each, the revision and digest it records."""
    where = root / name
    meta = where / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    for p, d in files.items():
        (where / p).write_bytes(d)
        r = records[p]
        etag = hashlib.sha256(r).hexdigest() if p in LFS else oid(r)
        (meta / f"{p}.metadata").write_text(f"{revision}\n{etag}\n1.0\n")
    return where


def hub(root: Path, revision: str, files: dict = FILES) -> Path:
    """A hub cache's snapshot of `revision`: each file a link to the blob its digest names."""
    repo = root / "models--org--toy"
    (repo / "blobs").mkdir(parents=True, exist_ok=True)
    snap = repo / "snapshots" / revision
    snap.mkdir(parents=True)
    for p, d in files.items():
        blob = hashlib.sha256(d).hexdigest() if p in LFS else oid(d)
        (repo / "blobs" / blob).write_bytes(d)
        os.symlink(f"../../blobs/{blob}", snap / p)
    return snap


@pytest.mark.parametrize("level", weights.LEVELS)
def test_the_first_root_that_holds_the_revision_whole_serves(tmp_path, level):
    """A hub without the revision, then a directory of the repo's name holding it: the directory serves, the hub's
    candidate is shown absent. A variant's directory (the repo's name with more after it) is never a candidate."""
    local_dir(tmp_path / "models", "toy-Variant")
    where = local_dir(tmp_path / "models", "toy")
    path, evidence = weights.resolve(
        [f"hub:{tmp_path / 'hub'}", f"dir:{tmp_path / 'models'}"], manifest(), level
    )
    assert path == where and evidence["verified"] == level and evidence["path"] == str(where)
    assert [c["problems"] for c in evidence["candidates"]] == [["absent"], []]
    assert all("Variant" not in c["path"] for c in evidence["candidates"])
    # the files a server reads: the README is not one, the two shards the index names are
    assert (evidence["candidates"][-1]["files"], evidence["candidates"][-1]["shards"]) == (4, 2)


def test_a_hub_snapshot_of_the_revision_serves_and_one_of_another_revision_is_named(tmp_path):
    hub(tmp_path, OTHER)
    path, evidence = weights.resolve([f"hub:{tmp_path}"], manifest(), "records")
    assert path is None and evidence["verified"] is None
    assert evidence["candidates"][0]["problems"] == [
        f"no snapshot of {REVISION}; the cache holds ['{OTHER}']"
    ]
    snap = hub(tmp_path, REVISION)
    path, evidence = weights.resolve([f"hub:{tmp_path}"], manifest(), "content")
    assert path == snap and evidence["verified"] == "content"


def test_another_revision_downloaded_under_the_name_does_not_serve(tmp_path):
    """Its records name the other revision; at "content" its bytes differ from the manifest's."""
    changed = FILES | {"model-00002-of-00002.safetensors": b"\3" * 64}
    local_dir(tmp_path, "toy", changed, revision=OTHER, records=changed)
    for level in weights.LEVELS:
        path, evidence = weights.resolve([f"dir:{tmp_path}"], manifest(), level)
        problems = evidence["candidates"][0]["problems"]
        assert path is None and evidence["verified"] is None
        assert (
            any("content hashes to" in p for p in problems)
            if level == "content"
            else ("config.json: recorded at revision " + OTHER in problems)
        )


def test_records_that_claim_the_revision_over_other_bytes_pass_records_and_fail_content(tmp_path):
    """Records are what a download wrote: "records" trusts them, "content" checks the bytes."""
    name = "model-00001-of-00002.safetensors"
    changed = FILES | {name: b"\4" * 64}
    local_dir(tmp_path, "toy", changed)
    assert weights.resolve([f"dir:{tmp_path}"], manifest(), "records")[1]["verified"] == "records"
    path, evidence = weights.resolve([f"dir:{tmp_path}"], manifest(), "content")
    assert path is None
    assert evidence["candidates"][0]["problems"] == [
        f"model-00001-of-00002.safetensors: content hashes to {hashlib.sha256(changed[name]).hexdigest()}"
    ]


def test_a_missing_shard_or_a_short_file_does_not_serve(tmp_path):
    where = local_dir(tmp_path, "toy")
    (where / "model-00002-of-00002.safetensors").unlink()
    (where / "config.json").write_bytes(b"{}")
    path, evidence = weights.resolve([f"dir:{tmp_path}"], manifest(), "content")
    assert path is None
    assert evidence["candidates"][0]["problems"] == [
        f"config.json: 2 bytes, not {len(FILES['config.json'])}",
        "model-00002-of-00002.safetensors: missing",
    ]


def test_an_index_naming_shards_the_manifest_lacks_does_not_serve(tmp_path):
    index = json.dumps(
        {"weight_map": {"x": "model-00001-of-00002.safetensors", "z": "extra.safetensors"}}
    ).encode()
    files = FILES | {"model.safetensors.index.json": index}
    local_dir(tmp_path, "toy", files, records=files)
    path, evidence = weights.resolve([f"dir:{tmp_path}"], manifest(files), "records")
    assert path is None
    assert evidence["candidates"][0]["problems"] == [
        "the index names shards the manifest lacks ['extra.safetensors'] and lacks ['model-00002-of-00002.safetensors']"
    ]


def test_the_manifest_is_read_from_hf_endpoint_and_waits_out_a_rate_limit(monkeypatch):
    """A hub that answers 429 once, then the revision's tree: the manifest has its files, LFS ones by sha256."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    asked = []

    class Hub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            asked.append(self.path)
            if len(asked) == 1:
                body, code = json.dumps({"error": "slow down", "retryAfter": 0}).encode(), 429
            else:
                tree = [
                    {"type": "directory", "path": "d", "oid": "x", "size": 0},
                    {"type": "file", "path": "config.json", "oid": "c" * 40, "size": 2},
                    {
                        "type": "file",
                        "path": "w.safetensors",
                        "oid": "o" * 40,
                        "size": 9,
                        "lfs": {"oid": "s" * 64},
                    },
                ]
                body, code = json.dumps(tree).encode(), 200
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}/")
    try:
        m = weights.manifest("org/toy", REVISION)
    finally:
        server.shutdown()
    assert asked == [f"/api/models/org/toy/tree/{REVISION}?recursive=true"] * 2
    assert m["files"] == [
        {"path": "config.json", "size": 2, "oid": "c" * 40, "sha256": None},
        {"path": "w.safetensors", "size": 9, "oid": "o" * 40, "sha256": "s" * 64},
    ]
