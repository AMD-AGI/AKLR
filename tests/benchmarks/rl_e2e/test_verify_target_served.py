# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/verify_target_served.py on made-up engine logs: the hooks, the AITER provider, the weight epochs, the routing
replay, and which line of a scheduler shows an operator served."""

import pytest
from rl_e2e.gates import verify_target_served
from rl_e2e.gates.gate_common import MOE_BLOCK_ROUTES, SELECT_EXPERTS

ROUTES, PIDS = verify_target_served.REQUIRED_ROUTES, (41, 42, 43, 44)
OP = "[aklr op] pid=41 contract={} scenario=dim4096 point={} result={} kernel={} reason=-"
TRACED = OP.format("gemm@1.0", "m=1", "fallback", "-")


def applied(pid: int, *, routes=ROUTES, count: int | None = None) -> str:
    return (f"aklr applied {count or len(routes)}/{len(routes)} sglang hooks on sglang 1.0.1; role=scheduler pid={pid} "
            f"targets={','.join(routes)}")  # fmt: skip


def provider(pid: int, asks: str = "true") -> str:
    return (f"aklr aiter_provider status; role=scheduler pid={pid} aiter_plugin=1 enabled=aklr asks_aklr={asks} "
            "kill_switch=false config_source=api eligible_ops=gemm_a16w16:1")  # fmt: skip


def epoch(pid: int, n: int) -> str:
    return f"[2026-12-17 10:05:00 PID{pid}] aklr weight epoch {n} (end_weight_update): 0 callbacks, weight_loader on 7 of 9 parameters"  # fmt: skip


HOOKED = [applied(pid) for pid in PIDS]
ASKING = [provider(pid) for pid in PIDS]
UPDATED = [epoch(pid, n) for pid in PIDS for n in (1, 2, 3)]


@pytest.mark.parametrize(
    ("lines", "said"),
    [
        ([*HOOKED, *ASKING, *UPDATED], None),
        ([*HOOKED[1:], *ASKING, *UPDATED], "[MISSING ENGINES]"),
        ([*HOOKED, applied(41, count=len(ROUTES) - 1), *ASKING, *UPDATED], f"applied {len(ROUTES) - 1}/{len(ROUTES)} hooks"),
        ([*HOOKED, *ASKING, *UPDATED, "ERROR Failed to load plugin aklr from group sglang.srt.plugins"], "Failed to load plugin"),
        ([*HOOKED, provider(41, "false"), *ASKING[1:], *UPDATED], "[AITER PROVIDER UNCONFIRMED]"),
        ([*HOOKED, *ASKING, *UPDATED[1:]], "expected 1..3"),
        ([*HOOKED, *ASKING, *UPDATED, epoch(44, 3)], "not strictly increasing"),
        ([*HOOKED, applied(50, routes=(*ROUTES, SELECT_EXPERTS)), *ASKING, *UPDATED], "select_experts is hooked"),
        ([*HOOKED, *ASKING, *UPDATED, OP.format("qwen2_moe_router_experts@1.0", "n=1", "served", "triton:s:0")],
         "a whole MoE block was served"),
        ([*HOOKED, *ASKING, *UPDATED,
          f"[aklr plugin] pid=41 framework=sglang target={MOE_BLOCK_ROUTES[0]} route=aklr.x result=served reason=-"],
         "the block's router is skipped"),
    ],
    ids=["whole", "an engine missing", "a hook missing", "not loaded", "AITER does not ask", "an epoch lost", "an epoch counted twice",
         "select_experts hooked", "a block served by an op", "a block served by its route"],
)  # fmt: skip
def test_the_engines_are_guarded(lines, said):
    result = verify_target_served.verify("\n".join([*lines, TRACED]), expected_engines=4, aiter_mode="stack", expect_weight_epochs=3)  # fmt: skip
    assert (result["verdict"] == "PASS") is (said is None) and (said or "") in "\n".join(result["errors"])


def test_a_log_without_a_trace_does_not_pass_the_replay_guard():
    assert not verify_target_served.routing_replay_guard("\n".join(HOOKED))["pass"]


KERNEL = "flydsl:dim4096:dddddddddddd"
TARGET = {"workload_key": "n=8", "contract_id": "fused_moe@1.0", "scenario": "dim4096", "point": "n=8,dim=4096",
          "kernel_refs": [KERNEL]}  # fmt: skip


@pytest.mark.parametrize(
    ("contract", "point", "result", "kernel", "state"),
    [
        ("fused_moe@1.0", "n=8,dim=4096", "served", KERNEL, "served"),
        ("fused_moe@1.0", "n=8,dim=4096", "served", "hip:dim4096:dddddddddddd", "other_kernel"),
        ("fused_moe@1.0", "n=8,dim=4096", "fallback", "-", "fallback"),
        ("fused_moe@1.0", "n=16,dim=4096", "served", KERNEL, "other_point_only"),
        ("gemm@1.0", "n=8,dim=4096", "served", KERNEL, "absent"),
    ],
)
def test_an_operator_is_served_by_its_kernel_at_its_point_and_nothing_else_stands_in(
    contract, point, result, kernel, state
):
    log = f"{applied(41)}\n{OP.format(contract, point, result, kernel)}"
    ops = verify_target_served.read_processes(log)["processes"][41]["ops"]
    assert verify_target_served.judge_target(TARGET, ops)["state"] == state
