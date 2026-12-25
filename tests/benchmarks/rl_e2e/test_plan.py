# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""plan.py: when the daily run takes a node, and who may start one by hand."""

import json
from pathlib import Path

import pytest
from rl_e2e import plan


def group(out: Path, *flags: str) -> dict:
    argv = ["--commit", "c" * 40, "--aiter-sha", "a" * 40, "--out", str(out), *flags]
    assert plan.main(argv) == 0
    (planned,) = json.loads((out / "manifest.json").read_text())["groups"]
    return planned


@pytest.mark.parametrize(
    ("complete", "flags", "status"),
    [
        (True, (), "skipped"),
        (False, (), "planned"),
        (True, ("--commit", "0" * 40), "planned"),
        (True, ("--aiter-sha", "0" * 40), "planned"),
        (True, ("--force",), "planned"),
    ],
)
def test_only_a_complete_result_under_the_same_run_key_is_not_measured_again(
    tmp_path, complete, flags, status
):
    first, latest = group(tmp_path / "first"), tmp_path / "latest.json"
    published = {first["key"]: {"run_key": first["run_key"], "complete": complete}}
    latest.write_text(json.dumps({"schema": plan.SCHEMA, "groups": published}))
    assert first["status"] == "planned"
    assert group(tmp_path / "again", "--latest", str(latest), *flags)["status"] == status


@pytest.mark.parametrize(("was", "now"), [("steps: 25", "steps: 26"), ("@sha256:5", "@sha256:0")])
def test_another_recipe_or_image_is_another_run_key(tmp_path, monkeypatch, was, now):
    config, before = plan.CONFIG.read_text(), group(tmp_path / "before")
    assert was in config
    (tmp_path / "changed.yaml").write_text(config.replace(was, now))
    monkeypatch.setattr(plan, "CONFIG", tmp_path / "changed.yaml")
    assert group(tmp_path / "after")["run_key"] != before["run_key"]


def test_a_manual_run_needs_an_allowlisted_reviewer(tmp_path):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers:\n  - alice\n")
    flags = ("--allowlist", str(allowlist), "--manual-ref", "refs/heads/main", "--manual-actor")
    assert group(tmp_path / "plan", *flags, "alice")["status"] == "planned"
    argv = ["--commit", "c", "--aiter-sha", "a", "--out", str(tmp_path / "refused"), *flags, "mallory"]
    assert plan.main(argv) == 1
