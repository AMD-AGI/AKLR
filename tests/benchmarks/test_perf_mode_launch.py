# SPDX-License-Identifier: MIT
"""A recipe's launch.modes adds arguments and environment to one AKLR mode only."""

from __future__ import annotations

import json
from pathlib import Path

from perf_utils.server import mode_launch

PERF = Path(__file__).resolve().parents[2] / "benchmarks/perf"
LAUNCH = {
    "command": ["python3", "-m", "sglang.launch_server"],
    "env": {"A": "1", "SGLANG_PLUGINS": "x"},
    "modes": {"enabled": {"args": ["--enable-amd-monokernel"], "env": {"SGLANG_PLUGINS": "aklr"}}},
}


def test_a_mode_takes_its_own_args_and_env():
    command, env = mode_launch(LAUNCH, "enabled")
    assert command == ["python3", "-m", "sglang.launch_server", "--enable-amd-monokernel"]
    assert env == {"A": "1", "SGLANG_PLUGINS": "aklr"}


def test_the_other_mode_and_a_launch_without_modes_are_unchanged():
    assert mode_launch(LAUNCH, "disabled") == (LAUNCH["command"], LAUNCH["env"])
    plain = {"command": ["serve"], "env": {"A": "1"}}
    assert mode_launch(plain, "enabled") == (["serve"], {"A": "1"})


def test_mode_launch_leaves_the_recipe_as_it_is():
    before = json.dumps(LAUNCH, sort_keys=True)
    mode_launch(LAUNCH, "enabled")
    assert json.dumps(LAUNCH, sort_keys=True) == before


def test_v4_pro_asks_for_the_monokernel_in_aklrs_mode_only():
    recipes = [
        json.loads((PERF / "e2e_perf/recipes/DeepSeek/mi355x/sglang/serving.dsv4pro-fp4.json").read_text())[
            "launch"
        ]
    ] + [
        point["launch"]
        for point in json.loads(
            (PERF / "agentx/recipes/DeepSeek/mi355x/sglang/serving.dsv4pro-fp4.json").read_text()
        )["points"]
    ]
    for launch in recipes:
        off, off_env = mode_launch(launch, "disabled")
        on, on_env = mode_launch(launch, "enabled")
        assert "--enable-amd-monokernel" not in off and on[-1] == "--enable-amd-monokernel"
        assert on_env["SGLANG_PLUGINS"] == "aklr" and on_env["SGLANG_DSV4_UNIFIED_KV_FP8"] == "1"
        assert off_env["SGLANG_DSV4_UNIFIED_KV_FP8"] == "1"
