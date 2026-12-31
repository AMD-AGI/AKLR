# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the change-set primitives (pipeline/change_set.py)."""

from kernel_agents.pipeline.change_set import (
    FilePatch,
    Lever,
    parse_patch_bundle,
    validate_change_set,
)


def _change_set() -> Lever:
    return Lever.from_dict(
        {
            "name": "fused_epilogue",
            "patch_bundle": [
                {"path": "kernel.py", "unified_diff": "@@ -1 +1 @@\n-a\n+b\n"},
                {"path": "launcher.py", "new_content": "x = 1\n"},
            ],
        }
    )


def test_from_dict_infers_change_set_kind():
    cs = _change_set()
    assert cs.kind == "change_set"
    assert [p.path for p in cs.patch_bundle] == ["kernel.py", "launcher.py"]
    assert Lever.from_dict({"name": "plain"}).kind == "config"


def test_validate_change_set_requires_exactly_one_edit_form():
    bad = Lever(name="x", patch_bundle=[FilePatch(path="a.py")])
    assert any("exactly one" in p for p in validate_change_set(bad))
    both = Lever(name="x", patch_bundle=[FilePatch(path="a.py", unified_diff="@@", new_content="z")])
    assert any("exactly one" in p for p in validate_change_set(both))
    assert validate_change_set(_change_set()) == []


def test_validate_change_set_rejects_empty_path_and_dupes():
    dup = Lever(
        name="x",
        patch_bundle=[
            FilePatch(path="a.py", new_content="1"),
            FilePatch(path="a.py", unified_diff="@@"),
            FilePatch(path="", new_content="2"),
        ],
    )
    probs = validate_change_set(dup)
    assert any("more than once" in p for p in probs)
    assert any("empty path" in p for p in probs)


def test_parse_extracts_patch_bundle_from_json_block():
    text = (
        "Here is the coordinated change.\n"
        '```json\n{"patch_bundle": ['
        '{"path": "a.py", "new_content": "x=1"},'
        '{"path": "b.cu", "unified_diff": "@@ -1 +1 @@"}]}\n```\n'
        "Done."
    )
    patches = parse_patch_bundle(text)
    assert [p.path for p in patches] == ["a.py", "b.cu"]
    assert patches[0].new_content == "x=1"
    assert patches[1].unified_diff == "@@ -1 +1 @@"


def test_parse_last_valid_block_wins():
    text = (
        '```json\n{"patch_bundle": [{"path": "old.py", "new_content": "1"}]}\n```\n'
        '```json\n{"patch_bundle": [{"path": "new.py", "new_content": "2"}]}\n```'
    )
    assert [p.path for p in parse_patch_bundle(text)] == ["new.py"]


def test_parse_returns_empty_on_no_or_bad_json():
    assert parse_patch_bundle("no code block here") == []
    assert parse_patch_bundle("```json\n{not valid json}\n```") == []
