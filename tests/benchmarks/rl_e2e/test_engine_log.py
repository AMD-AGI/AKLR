# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/engine_log.py on made-up engine logs: each way AKLR or a weight update goes wrong in an engine, through the
checks of gates/pair_verdict.py that read them, and what an AKLR-on arm must serve."""

from pathlib import Path

import pytest
import yaml
from rl_e2e.gates import pair_verdict
from rl_e2e.gates.engine_log import RECIPE, REQUIRED_ROUTES, expected_targets, judge_served, read_schedulers
from rl_e2e.gates.gate_common import SELECT_EXPERTS

from tests.benchmarks.rl_e2e import engine_lines as lines
from tests.benchmarks.rl_e2e.engine_lines import PIDS, applied, compared, dispatched, epoch

REPO = Path(__file__).resolve().parents[3]


def checks_of(off: list[str], on: list[str]) -> dict:
    return pair_verdict.mechanism_checks({"off": "\n".join(off), "on": "\n".join(on)}, updates=3)


@pytest.mark.parametrize(
    ("check", "dropped", "added", "said"),
    [
        ("aklr_hooked_and_traced", applied(501), "", "3 schedulers confirmed their hooks, 4 expected"),
        ("aklr_hooked_and_traced", "", applied(501, routes=REQUIRED_ROUTES[1:]), "501 did not hook"),
        ("aklr_hooked_and_traced", "", applied(501, asks="false"), "aiter does not ask AKLR"),
        ("aklr_hooked_and_traced", "[aklr op] pid=501", "", "501 logged no [aklr op]"),
        ("aklr_hooked_and_traced", "", "Failed to apply hooks to sglang.srt.x", "Failed to apply"),
        ("weight_epochs", epoch(501, 2), "", "logged the weight epochs [1, 3], expected 1..3"),
        ("weight_epochs", "", epoch(501, 4), "logged the weight epochs [1, 2, 3, 4], expected 1..3"),
        ("weight_epochs", epoch(501, 3), epoch(501, 3, loaders=783), "[783, 784]"),
        ("weight_epochs", "", "Traceback (most recent call last):", "1 failure lines in the AKLR-on"),
        ("weight_update_equal", compared(504), compared(501), "3 of 4 engines compared"),
        ("weight_update_equal", "", "check tensor equality failed: layers.3", "layers.3"),
        ("routing_replay_guard", "", applied(501, routes=(*REQUIRED_ROUTES, SELECT_EXPERTS)), "is hooked"),
        ("routing_replay_guard", "", dispatched(501, 1, contract="qwen2_moe_router@1.0"), "MoE block"),
    ],
)
def test_each_way_an_engine_goes_wrong_fails_its_check_alone(check, dropped, added, said):
    on = [line for line in lines.on(3) if not dropped or dropped not in line]
    checks = checks_of(lines.OFF, [*on, added])
    assert [name for name, found in checks.items() if not found["pass"]] == [check]
    assert said in "\n".join(checks[check]["problems"])


@pytest.mark.parametrize(
    ("check", "added", "said"),
    [
        ("aklr_hooked_and_traced", lines.HOOKED, "it is no control arm"),
        ("weight_epochs", "HIP out of memory", "1 failure lines in the AKLR-off arm's log"),
    ],
)
def test_the_off_arm_is_held_to_its_part(check, added, said):
    checks = checks_of([*lines.OFF, added], lines.on(3))
    assert [name for name, found in checks.items() if not found["pass"]] == [check]
    assert said in checks[check]["problems"][0]


@pytest.mark.parametrize(
    ("served", "speedup", "state"),
    [
        ([dispatched(pid, 1) for pid in PIDS], 1.05, "SERVED"),
        ([dispatched(501, 1)], 1.05, "PARTIAL"),
        ([dispatched(501, 1, kernel="hip:gemm:dddddddddddd")], 1.05, "NO_TARGET_SERVED"),
        ([dispatched(501, 1).replace("scenario=gemm", "scenario=other")], 1.05, "NO_TARGET_SERVED"),
        ([dispatched(501, 1), dispatched(501, 1, contract="a@1.0")], 1.05, "UNREGISTERED_SERVED"),
        ([dispatched(501, 1)], 1.04, "NOTHING_QUALIFIED"),
    ],
)
def test_an_arm_is_judged_by_the_kernels_its_checkout_registers(tmp_path, served, speedup, state):
    for path, text in {lines.SCHEMA: lines.schema(speedup), RECIPE: lines.recipe()}.items():
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).write_text(text)
    schedulers = read_schedulers("\n".join([*map(applied, PIDS), *served]))
    assert judge_served(schedulers, lines.MODEL, tmp_path)["state"] == state
    assert judge_served({}, lines.MODEL, tmp_path)["state"] == "NOT_JUDGED"
    (tmp_path / RECIPE).write_text(lines.recipe("gone.json"))
    assert judge_served(schedulers, lines.MODEL, tmp_path)["state"] == "NOT_JUDGED"


def test_the_recipe_registers_kernels_of_this_checkout():
    # a kernel's file is named by its content: the registration follows it, or nothing is judged
    registered = yaml.safe_load((REPO / RECIPE).read_text())["models"][lines.MODEL]["daily"]["expect_served"]
    assert any(target["qualified"] for target in expected_targets(REPO, registered))
