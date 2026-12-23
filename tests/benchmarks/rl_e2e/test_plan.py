# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""plan.py: when the daily run takes the node, who may start one by hand, and what its run key covers."""

import json
import re
from pathlib import Path

import pytest
import yaml
from rl_e2e import plan


def group(out: Path, *flags: str) -> dict:
    argv = ["--commit", "c" * 40, "--aiter-mode", "stack", "--aiter-sha", "a" * 40, "--out", str(out), *flags]
    assert plan.main(argv) == 0
    (planned,) = json.loads((out / "manifest.json").read_text())["groups"]
    return planned


@pytest.mark.parametrize(
    ("published", "flags", "status"),
    [
        ({}, (), "skipped"),
        ({"complete": False}, (), "planned"),
        ({}, ("--commit", "0" * 40), "planned"),
        ({}, ("--force",), "planned"),
    ],
)
def test_only_a_complete_result_under_the_same_run_key_is_not_measured_again(
    tmp_path, published, flags, status
):
    first = group(tmp_path / "first")
    latest = {"schema": plan.LATEST_SCHEMA, "groups": {first["key"]: {"run_key": first["run_key"], "complete": True, **published}}}  # fmt: skip
    (tmp_path / "latest.json").write_text(json.dumps(latest))
    assert first["status"] == "planned"
    assert group(tmp_path / "again", "--latest", str(tmp_path / "latest.json"), *flags)["status"] == status


@pytest.mark.parametrize(
    ("actor", "ref", "code"),
    [
        ("a-reviewer", "refs/heads/main", 0),
        ("someone", "refs/heads/main", 1),
        ("a-reviewer", "refs/heads/topic", 1),
    ],
)
def test_a_manual_run_needs_an_allowlisted_reviewer_and_main(tmp_path, actor, ref, code):
    (tmp_path / "allowlist.yaml").write_text("reviewers:\n  - a-reviewer\n")
    argv = ["--commit", "c", "--aiter-mode", "stack", "--aiter-sha", "a", "--out", str(tmp_path / "plan"),
            "--allowlist", str(tmp_path / "allowlist.yaml"), "--manual-actor", actor, "--manual-ref", ref]  # fmt: skip
    assert plan.main(argv) == code


def test_the_recipe_in_the_run_key_holds_the_arguments_the_runner_passes():
    runner = (plan.REPO / "runners" / "run_miles_grpo.sh").read_text()
    block = runner.split("# miles_args of recipes/qwen35_35b_4p4_async.yaml\n")[1].split('  "${EXTRA[@]}"')[0]
    passed = {
        flag: value or "True"
        for flag, _, value in (line.strip().partition(" ") for line in block.splitlines())
    }
    recorded = yaml.safe_load((plan.REPO / "recipes" / "qwen35_35b_4p4_async.yaml").read_text())["miles_args"]

    def number(value: object) -> object:
        return float(str(value)) if re.fullmatch(r"[\d.]+(e-?\d+)?", str(value)) else str(value)

    assert {k: number(v) for k, v in passed.items()} == {k: number(v) for k, v in recorded.items()}
