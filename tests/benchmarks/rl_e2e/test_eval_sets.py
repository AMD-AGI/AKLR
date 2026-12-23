# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""eval_sets.py: the fixed eval set is built from its source as the manifest names it, or not at all."""

from __future__ import annotations

import hashlib
import json

import pytest
from rl_e2e import eval_sets, run_track_b


@pytest.fixture
def source(tmp_path):
    """A made-up MATH-500 file, and the manifest of two problems of it."""
    path = tmp_path / "test.jsonl"
    rows = [{"unique_id": f"p{i}", "problem": f"{i}?", "answer": str(i)} for i in range(5)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    wanted = "\n".join(eval_sets.math500_lines(rows, ["p3", "p1"])) + "\n"
    sets = [{"name": "math500_100", "file": "math500_100.jsonl", "problems": 2, "ids": ["p3", "p1"],
             "sha256": hashlib.sha256(wanted.encode()).hexdigest(), "source": {"sha256": eval_sets.sha256_file(path)}}]  # fmt: skip
    return {"schema": eval_sets.MANIFEST_SCHEMA, "sets": sets, "sha256": eval_sets.set_digest(sets)}, path


def test_the_set_is_built_in_the_manifests_order_and_a_changed_file_is_told(source, tmp_path):
    manifest, math500 = source
    eval_sets.build(manifest, math500, tmp_path / "out")
    built = tmp_path / "out" / "math500_100.jsonl"
    assert [row["label"] for row in eval_sets.read_jsonl(built)] == ["3", "1"]
    built.write_text('{"label": "3"}\n')
    assert "math500_100.jsonl: sha256" in eval_sets.check(manifest, tmp_path / "out")[0]
    built.unlink()
    assert "is not in" in eval_sets.check(manifest, tmp_path / "out")[0]


def test_the_set_is_not_built_from_another_source(source, tmp_path):
    manifest, math500 = source
    math500.write_text(math500.read_text() + "\n")
    with pytest.raises(ValueError, match="not the MATH-500 file"):
        eval_sets.build(manifest, math500, tmp_path / "out")


def test_the_committed_manifest_holds_its_own_digest():
    (path,) = (run_track_b.REPO / "recipes" / "eval_sets").glob("*.json")
    manifest = json.loads(path.read_text())
    assert eval_sets.set_digest(manifest["sets"]) == manifest["sha256"]
    assert manifest["problems"] == sum(s["problems"] for s in manifest["sets"])
