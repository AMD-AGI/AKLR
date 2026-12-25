# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The comment's account of a capture: what it verified, what it changed in the recipe, where its traces are."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from problem_setting import comment

CAPTURE = {
    "verified": {"recipe": "r" * 64, "weights": "content"},
    "weights": {"repo": "org/toy", "revision": "a" * 40, "path": "/models/toy", "reused": {"from": "dry1"}},
    "passes": {
        "timing": {
            "complete": True,
            "server": {"changes": [["--admin-api-key", "<key>", "the profiler's endpoints are an admin's"]]},
            "traces": [{"file": "traces/w0/t.json.gz", "bytes": 2**30, "sha256": "s"}],
        },
        "shape": {"complete": False, "error": "CaptureError: no trace", "server": None, "traces": []},
    },
}


def test_the_capture_says_what_it_verified_changed_and_did_not_return():
    lines = "\n".join(comment.capture_lines(CAPTURE))
    assert "image: stack.json's pin, not checked against its registry" in lines
    assert "org/toy@aaaaaaaaaaaa at `/models/toy`, every file a server reads checked by its content" in lines
    assert "(hashed by dry1, unchanged since)" in lines
    assert "timing pass: complete; the recipe as it serves but `--admin-api-key`" in lines
    assert "its 1 traces (1.0 GiB) are not in the evidence" in lines
    assert "shape pass: INCOMPLETE: CaptureError: no trace; the recipe as it serves but nothing" in lines
    verified = CAPTURE | {"verified": CAPTURE["verified"] | {"image": "sha256:" + "0" * 64}}
    assert "image: `sha256:000000000000`, as its registry names it" in "\n".join(
        comment.capture_lines(verified)
    )
