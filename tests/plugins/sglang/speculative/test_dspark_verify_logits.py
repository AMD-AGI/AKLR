# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""When DSpark's verify logits, left on the TP ranks' shards by a static verify graph, are gathered (sglang 1.0.0):
a step that something reads after the graph's own greedy accept, and a head SGLang does not run as a plain
matmul."""

import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from aklr.plugins.sglang.speculative import dspark_verify_logits


@pytest.mark.parametrize(
    "return_logprob, watermarked, read",
    [(False, False, False), (True, False, True), (False, True, True), (True, True, True)],
    ids=["nothing", "logprobs", "watermark", "both"],
)
def test_a_folded_step_s_logits_are_read_after_its_accept_for_logprobs_or_a_watermark(
    return_logprob, watermarked, read
):
    """SGLang 1.0.0's DSpark worker forces a watermark on the verify logits after a folded greedy accept too."""
    batch = NS(return_logprob=return_logprob, sampling_info=NS(has_watermark_candidates=watermarked))
    assert dspark_verify_logits.logits_read_after_accept(batch) is read


def test_a_batch_without_sampling_info_has_no_watermark():
    assert (
        dspark_verify_logits.logits_read_after_accept(NS(return_logprob=False, sampling_info=None)) is False
    )


@pytest.fixture
def platform(monkeypatch):
    """SGLang's platform checks and SGLANG_USE_AITER, as the installed SGLang's logits processor reads them."""

    def set_platform(*, hip, gfx1250, aiter):
        device = ModuleType("sglang.srt.utils.device")
        device.is_hip = lambda: hip
        device.is_gfx1250_supported = lambda: gfx1250
        environ = ModuleType("sglang.srt.environ")
        environ.envs = NS(SGLANG_USE_AITER=NS(get=lambda: aiter))
        monkeypatch.setitem(sys.modules, "sglang.srt.utils.device", device)
        monkeypatch.setitem(sys.modules, "sglang.srt.environ", environ)

    return set_platform


@pytest.mark.parametrize(
    "hip, gfx1250, aiter, gemm",
    [
        (True, True, True, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
    ],
    ids=["gfx1250 with aiter", "gfx1250 without aiter", "gfx950", "not hip"],
)
def test_sglang_s_bf16_head_is_aiter_s_gemm_on_gfx1250_with_aiter(platform, hip, gfx1250, aiter, gemm):
    """SGLang 1.0.0 runs a bf16 lm_head through aiter's tuned GEMM there, whose rounding the shard's matmul does
    not keep: those verify logits are SGLang's."""
    platform(hip=hip, gfx1250=gfx1250, aiter=aiter)
    assert dspark_verify_logits.sglang_head_is_aiter_gemm() is gemm
