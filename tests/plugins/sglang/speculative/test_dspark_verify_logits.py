# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which SGLang functions DSpark's verify logits step (dspark_verify_logits) wraps on each release it serves: 1.0
builds the verify executor in a method of its own and takes the static tail's argmax from its sampling kernels."""

import pytest

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative import dspark_verify_logits

VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
SHARED = {
    "sglang.srt.layers.logits_processor.LogitsProcessor._get_logits",
    f"{VERIFY}.DsparkVerifyEpilogue.capture_hook",
    f"{VERIFY}.DsparkVerifyEpilogue.begin_static_step",
    f"{VERIFY}.TargetVerifyExecutor._forward_prepared_verify",
}
TARGETS = {
    "0.5.23": SHARED | {f"{VERIFY}.DsparkVerifyEpilogue.__init__", f"{VERIFY}._row_argmax"},
    "1.0.0.dev20261206": SHARED
    | {
        "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2._build_verify_executor",
        f"{VERIFY}.sampling_argmax",
    },
}
TARGETS["1.0.0"] = TARGETS["1.0.0.dev20261206"]


@pytest.mark.parametrize("release", TARGETS)
def test_the_step_wraps_the_functions_its_release_runs_the_verify_through(release):
    wrapped = {
        declared.target
        for declared in hook.routes()
        if declared.route.__module__ == dspark_verify_logits.__name__
        and hook.sglang_version_matches(release, declared.versions)
    }
    assert wrapped == TARGETS[release]


@pytest.mark.parametrize("release", ["0.5.22", "1.0.0.dev20261130", "1.0.1"])
def test_the_step_wraps_nothing_on_a_release_it_was_not_tested_on(release):
    assert not any(
        declared.route.__module__ == dspark_verify_logits.__name__
        and hook.sglang_version_matches(release, declared.versions)
        for declared in hook.routes()
    )
