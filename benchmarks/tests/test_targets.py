# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""targets.yaml: the machines the benchmarks measure on, each a Machine of AKLR of its arch, with its runner."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from utils import targets
from utils.gh import ConfigError

MI355X = {
    "machine": "MI355X",
    "arch": "gfx950",
    "gpu_name_pattern": r"\bMI355X\b",
    "gpu_count": 8,
    "runner": "aklr-gpu-mi355x",
}


def load(tmp_path: Path, **entries) -> dict:
    path = tmp_path / "targets.yaml"
    path.write_text(yaml.safe_dump({"targets": entries}))
    return targets.load_targets.__wrapped__(path)


def test_the_machines_are_known_to_aklr_with_their_arch():
    machines = targets.known_machines()
    assert (machines["MI355X"], machines["MI300X"]) == ("gfx950", "gfx942")


def test_each_machine_has_its_runner_and_gpus():
    assert targets.load_targets()["mi355x"] == MI355X
    assert targets.runner("mi300x") == "aklr-gpu-mi300x"
    assert targets.hardware("mi300x") == {
        "gpu_name_pattern": r"\bMI300X\b",
        "gpu_arch": "gfx942",
        "gpu_count": 8,
    }


@pytest.mark.parametrize(
    ("target_id", "change", "message"),
    [
        ("mi355", {}, "a Machine's name in lower case"),
        ("mi355x", {"machine": "MI999X"}, "a Machine's name in lower case"),
        ("mi355x", {"arch": "gfx942"}, "MI355X is of gfx950"),
        ("mi355x", {"gpu_count": 0}, "gpu_count must be a positive integer"),
        ("mi355x", {"runner": " "}, "runner must be a nonempty string"),
        ("mi355x", {"gpu_name_pattern": "("}, "invalid gpu_name_pattern"),
        ("mi355x", {"label": "x"}, "needs exactly"),
    ],
)
def test_a_target_off_the_rules_is_refused(tmp_path, target_id, change, message):
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, **{target_id: {**MI355X, **change}})


def test_an_unknown_target_is_refused():
    with pytest.raises(ConfigError, match="unknown target 'mi999x'"):
        targets.runner("mi999x")
