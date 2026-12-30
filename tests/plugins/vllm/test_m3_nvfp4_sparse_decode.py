# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's NVFP4 sparse decode route (``minimax_m3_nvfp4_sparse_decode_fly``): the op on the calls of 8 verify
rows a request into the MXFP8 output, vLLM's own call on every other."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.m3_nvfp4_sparse_decode import api

CALLEE = "vllm.models.minimax_m3.amd.ops.nvfp4_sparse_decode.host.minimax_m3_nvfp4_sparse_decode_fly"
(DECODE,) = (declared for declared in hook.routes() if declared.callee == CALLEE)


@pytest.fixture
def served(monkeypatch):
    """The op as a recorder that serves."""
    record = {}

    def op(**kwargs):
        record.update(kwargs)
        return kwargs["out_q"]

    monkeypatch.setattr(api, "m3_nvfp4_sparse_decode", op)
    return record


def _call(**overrides):
    kwargs = {
        "q": torch.zeros(16, 16, 128, dtype=torch.bfloat16),
        "kv_cache": "kv_cache",
        "topk_idx": "topk_idx",
        "block_table": "block_table",
        "seq_lens": "seq_lens",
        "sm_scale": 0.08838834764831845,
        "output": None,
        "k_scale": torch.tensor(0.5),
        "v_scale": torch.tensor(0.25),
        "decode_query_len": 8,
        "out_q": "out_q",
        "out_scale": "out_scale",
    }
    kwargs.update(overrides)
    return DECODE.route(**kwargs)


def test_the_route_is_on_vllms_nvfp4_sparse_decode_for_vllm_0_35():
    assert DECODE.caller.endswith("MiniMaxM3SparseRocmNvfp4Impl.forward_decode_mxfp8")
    assert DECODE.versions == ("0.35.0", "0.36.0")


def test_a_call_of_8_verify_rows_into_mxfp8_is_the_op_with_its_scales_as_one_value(served):
    assert _call() is None
    assert served["out_q"] == "out_q" and served["out_scale"] == "out_scale"
    assert served["k_scale"].shape == (1,) and float(served["k_scale"]) == 0.5
    assert served["v_scale"].shape == (1,) and float(served["v_scale"]) == 0.25


@pytest.mark.parametrize(
    "overrides",
    [
        {"decode_query_len": 4},  # another count of verify rows a request
        {"output": "bf16 output"},  # vLLM's bf16 output instead of the MXFP8 pair
        {"k_scale": None},  # no global scale
        {"sm_scale": 0.125},  # another head size's scale
        {"splits": 2},  # a caller's own split count
        {"waves_per_eu": 2},
    ],
)
def test_any_other_call_stays_vllms(served, overrides):
    assert _call(**overrides) is FallbackReason.OUT_OF_CONTRACT
    assert served == {}
