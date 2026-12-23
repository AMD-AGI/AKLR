# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/engine_log.py on made-up engine logs: each way AKLR or a weight update goes wrong in an engine, through the
checks of gates/pair_verdict.py that read them, and what an AKLR-on arm must serve."""

import pytest
from rl_e2e.gates import pair_verdict
from rl_e2e.gates.engine_log import REQUIRED_ROUTES, judge_served, read_schedulers
from rl_e2e.gates.gate_common import SELECT_EXPERTS

from tests.benchmarks.rl_e2e import engine_lines as lines
from tests.benchmarks.rl_e2e.engine_lines import PIDS, applied, compared, dispatched, epoch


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


REGISTERED = [{"schema": lines.SCHEMA, "workloads": ["m=1", "m=2"]}]


@pytest.mark.parametrize(
    ("served", "speedup", "registered", "state"),
    [
        ([dispatched(pid, rows) for pid in PIDS for rows in (1, 2)], 1.05, REGISTERED, "SERVED"),
        ([dispatched(501, 1)], 1.05, REGISTERED, "PARTIAL"),
        ([dispatched(501, 4)], 1.05, REGISTERED, "NO_TARGET_SERVED"),  # at another point
        ([dispatched(501, 1, kernel="hip:gemm:dddddddddddd")], 1.05, REGISTERED, "NO_TARGET_SERVED"),
        ([dispatched(501, 1), dispatched(501, 1, contract="a@1.0")], 1.05, REGISTERED, "UNREGISTERED_SERVED"),
        ([dispatched(501, 1)], 1.04, REGISTERED, "NOTHING_QUALIFIED"),
        ([dispatched(501, 1)], 1.05, [{"schema": "gone.json", "workloads": []}], "NOT_JUDGED"),
    ],
)
def test_an_arm_is_judged_by_the_registered_kernels(tmp_path, served, speedup, registered, state):
    (tmp_path / lines.SCHEMA).parent.mkdir(parents=True)
    (tmp_path / lines.SCHEMA).write_text(lines.schema(speedup))
    schedulers = read_schedulers("\n".join([*map(applied, PIDS), *served]))
    assert judge_served(schedulers, registered, tmp_path)["state"] == state
    assert judge_served({}, registered, tmp_path)["state"] == "NOT_JUDGED"
