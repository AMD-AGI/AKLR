# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/verify_target_served.py judge_expected: what the AKLR-on schedulers served, against the recipe's registrations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from rl_e2e import run_track_b
from rl_e2e.gates import verify_target_served

from tests.benchmarks.rl_e2e.track_b_runs import GEMM_SCHEMA, KERNEL_REF, REGISTERED

AKLR = Path(__file__).resolve().parents[3]
ROUTES = ",".join(verify_target_served.REQUIRED_ROUTES)
M16 = [{"schema": GEMM_SCHEMA, "workloads": ["m=16"]}]


def op(m: int, *, pid: int = 41, kernel: str = KERNEL_REF) -> str:
    return (f"[aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 point=m={m},n=2048,k=4096 "
            f"result=served kernel={kernel} reason=-")  # fmt: skip


SERVED = [op(m) for m in (1, 2, 4, 8)]


def judge(
    checkout: str, ops: list[str], *, registered: list[dict] | None = REGISTERED, early: str = ""
) -> dict:
    """On the log of an engine (pid 40) and its scheduler (41); `early` comes before they confirmed their hooks."""
    applied = "aklr applied 8/8 sglang hooks on sglang 1.0.1.dev99; role={} pid={} targets=" + ROUTES
    log = "\n".join([early, applied.format("engine", 40), applied.format("scheduler", 41), *ops])
    return verify_target_served.judge_expected(log, registered, aklr_root=checkout, aiter_mode="stack")


def edit_schema(checkout: str, change) -> None:
    path = Path(checkout) / GEMM_SCHEMA
    schema = json.loads(path.read_text())
    change(schema)
    path.write_text(json.dumps(schema))


def test_a_registration_the_checkout_measures_slower_is_not_asked_for(checkout):
    edit_schema(checkout, lambda s: s["workloads"][3].update(speedup=0.97))
    found = judge(checkout, SERVED[:3])
    assert (found["pass"], found["registered"], found["qualified"], found["qualified_and_served"]) == (True, 4, 3, 3)  # fmt: skip


@pytest.mark.parametrize(
    ("ops", "early", "said"),
    [
        (SERVED[1:], "", "m=1,n=2048,k=4096"),
        ([*SERVED[1:], op(1, pid=40)], "", "m=1,n=2048,k=4096"),  # the engine's process
        (SERVED[1:], op(1), "m=1,n=2048,k=4096"),  # before the hooks were confirmed
        ([*SERVED[1:], op(1, kernel="flydsl:gemm_n2048_k4096:000000000000")], "", "other_kernel"),
        ([*SERVED, op(1).replace("gemm@1.0", "fused_moe@1.0")], "", "['fused_moe@1.0'], which the recipe does not register"),
    ],
)  # fmt: skip
def test_the_scheduler_serves_every_qualified_registration_and_nothing_else(checkout, ops, early, said):
    found = judge(checkout, ops, early=early)
    assert not found["pass"] and said in found["problems"][0]


def test_a_mode_nothing_was_decided_for_fails_and_an_empty_list_is_held_to_nothing_served(checkout):
    undecided = judge(checkout, SERVED, registered=None)
    assert not undecided["pass"] and "registers nothing for aiter mode 'stack'" in undecided["problem"]
    assert judge(checkout, [], registered=[])["pass"] and not judge(checkout, SERVED, registered=[])["pass"]


def test_a_registration_that_leaves_nothing_to_verify_or_does_not_read_fails(checkout):
    assert "has no workload m=16" in judge(checkout, SERVED, registered=M16)["problem"]
    edit_schema(
        checkout, lambda s: s["workloads"].append({"axes": {"m": 16}, "accuracy": "passed", "speedup": 0.9})
    )
    assert "nothing is left to verify" in judge(checkout, [], registered=M16)["problems"][0]


def test_a_kernel_is_accepted_under_the_name_of_any_schema_that_holds_it(checkout):
    twin = Path(checkout) / GEMM_SCHEMA.replace("gemm_n2048_k4096", "gemm_twin")
    twin.parent.mkdir()
    twin.write_text((Path(checkout) / GEMM_SCHEMA).read_text().replace("gemm_n2048_k4096", "gemm_twin"))
    renamed = op(1, kernel=KERNEL_REF.replace("gemm_n2048_k4096", "gemm_twin"))
    assert judge(checkout, [renamed, *SERVED[1:]])["pass"]


def test_the_committed_recipes_registrations_read_against_this_checkout():
    (model,) = yaml.safe_load(run_track_b.CONFIG.read_text())["models"].values()
    targets = verify_target_served.expected_targets(str(AKLR), model["track_b"]["expect_served"]["stack"])
    assert [t["point"] for t in targets] == [f"m={m},n=2048,k=4096" for m in (1, 2, 4, 8)]
    assert any(t["qualified"] for t in targets)
