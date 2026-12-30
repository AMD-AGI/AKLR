# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Where a capture's problems stand at their point, from its own evidence only, CPU only: a route's target on the
captured call paths, a provider the served image has or lacks, a scalar its calls give once, and each kernel's time
counted once."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from problem_setting import lanes

ROUTED = "aklr/plugins/fw/models/toy/impls/triton/toy_moe_v1/a.json"
PROVIDED = "aklr/plugins/lib/provider/impls/gemm_v1/b.json"


@pytest.fixture
def aklr(tmp_path):
    """A checkout with a framework route over a toy MoE (its rows carry a scalar) and a library's provider gemm."""
    (tmp_path / "aklr/plugins/fw/models/toy").mkdir(parents=True)
    (tmp_path / "aklr/plugins/fw/models/toy/api.py").write_text(
        '@fw_route(\n    "fwlib.models.toy.ToyMoE.forward",\n)\n'
    )
    for f, scalars in ((ROUTED, {"scale": 2.0}), (PROVIDED, None)):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(json.dumps({"workloads": [{"axes": {"m": 4}, "scalars": scalars}]}))
    return tmp_path


def problem(status, contract, files, kernels=(("k1", 0.2),), parts=()):
    return {
        "status": status,
        "contract": contract,
        "schema_files": files,
        "kernels": [{"kernel": k, "phase": "decode", "share_of_all": s} for k, s in kernels],
        "parts": [{"kernel": k, "phase": "decode", "share_of_all": s, "shared": True} for k, s in parts],
        "missing_workloads": [{"m": 64}],
        "unverified": {"layout:out": "plain"},
    }


CALLS = {
    "route": {
        64: [{"args": {"cfg.scale": 2.5, "x": {"shape": [64, 8]}}, "_doc": "route.1.calls.json#calls[0]"}]
    }
}
FRAMES = {"/site/fwlib/models/toy.py(120): forward", "/site/other.py(3): helper"}


def test_a_routed_problem_whose_target_is_on_the_path_is_reachable_with_its_scalar(aklr):
    x = lanes.place(problem("add_rows", "toy_moe@1", [ROUTED]), aklr, {}, FRAMES, {}, CALLS)
    assert x["lane"] == "reachable" and x["why"] == []
    assert x["path"]["routes"] == {
        "fwlib.models.toy.ToyMoE.forward": "/site/fwlib/models/toy.py(120): forward"
    }
    assert x["scalars"] == {"scale": {"value": 2.5, "evidence": ["route.1.calls.json#calls[0]"]}}
    assert x["confirm"] == ["layout:out"]  # to confirm by hand, not a reason to wait


@pytest.mark.parametrize(
    "frames, calls, why",
    [
        (set(), CALLS, "no target of its routes is on the captured call paths"),
        (None, CALLS, "no call stacks"),
        (FRAMES, {}, "scalar scale: unknown (no recorded call gives it)"),
        (
            FRAMES,
            {"route": {64: CALLS["route"][64] + [{"args": {"scale": 3.0}, "_doc": "d"}]}},
            "calls give [2.5, 3.0]",
        ),
    ],
)
def test_what_the_capture_did_not_show_is_unknown_and_the_problem_waits(aklr, frames, calls, why):
    x = lanes.place(problem("add_rows", "toy_moe@1", [ROUTED]), aklr, {}, frames, {}, calls)
    assert x["lane"] == "evidence_short" and any(why in w for w in x["why"]), x["why"]


@pytest.mark.parametrize(
    "providers, lane",
    [
        ({"lib.plugin": False}, "provider_limited"),
        ({"lib.plugin": True}, "reachable"),
        ({}, "evidence_short"),
    ],
)
def test_a_provider_s_problem_stands_on_whether_the_served_image_has_it(aklr, providers, lane):
    files = {
        "gemm@1": [PROVIDED]
    }  # a new variant has no schema of its own: its contract's say where it lives
    x = lanes.place(problem("new_variant", "gemm@1", []), aklr, files, FRAMES, providers, {})
    assert x["lane"] == lane and x["path"]["provider"] == "lib.plugin"


def test_each_kernel_counts_once_in_a_lane_and_once_over_all(aklr):
    shared = (("q", 0.1),)
    plist = [
        problem("new_variant", "gemm@1", [], kernels=(), parts=shared),
        problem("new_variant", "gemm@1", [], kernels=(), parts=shared),
        problem("add_rows", "toy_moe@1", [ROUTED], kernels=(("moe", 0.3),), parts=shared),
        problem("manual", "x", [], kernels=(("m", 0.05),)),
    ]
    placed = [
        lanes.place(p, aklr, {"gemm@1": [PROVIDED]}, FRAMES, {"lib.plugin": False}, CALLS) for p in plist
    ]
    s = lanes.summary(plist, placed)
    assert [s[k]["problems"] for k in lanes.LANES] == [1, 2, 0, 1, 0]
    assert s["provider_limited"]["share"] == 0.1  # two problems on one shared kernel: its time once
    assert s["reachable"]["share"] == pytest.approx(0.4) and s["provider_limited"]["share_first"] == 0


@pytest.mark.parametrize("given, value", [([2.5], 2.5), ([2.0, 2.5], None), ([], 2.5)])
def test_a_scalar_the_op_was_given_goes_before_what_calls_give_and_only_as_one_value(aklr, given, value):
    p = problem("add_rows", "toy_moe@1", [ROUTED]) | {"scalars": {"scale": given} if given else {}}
    x = lanes.place(p, aklr, {}, FRAMES, {}, CALLS)
    assert x["scalars"]["scale"]["value"] == value and (x["lane"] == "reachable") is (value is not None)
