# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MiniMax-M3 sparse decode route (flash_decode_with_gqa_share_sparse, sglang 1.0.0): sglang's tensors go to
the op as they are; a sink, an NVFP4 cache, HiSparse slots, a quantized output, a scale other than the unit ones,
another softmax scale and a page size whose blocks are contiguous leave the call to sglang."""

import inspect

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.minimax_sparse_decode import api

TARGET = "sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse.flash_decode_with_gqa_share_sparse"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HEADS, KV_HEADS, DIM, SLOTS, REQS, CONTEXT, BLOCK, TOPK = 4, 8, 1, 16, 64, 3, 64, 16, 4


class Op:
    """The op's api: records each call, returns ``result``."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.ones_like(kwargs["q"])


def call(**overrides):
    """flash_decode_with_gqa_share_sparse's arguments as MiniMax-M3's decode passes them, then ``overrides``."""
    arguments = {
        "q": torch.zeros(ROWS, HEADS, DIM, dtype=torch.bfloat16),
        "sink": None,
        "k_cache": torch.zeros(SLOTS, KV_HEADS, DIM, dtype=torch.float8_e4m3fn),
        "v_cache": torch.zeros(SLOTS, KV_HEADS, DIM, dtype=torch.float8_e4m3fn),
        "req_to_token": torch.zeros(REQS, CONTEXT, dtype=torch.int32),
        "seq_lens": torch.full((ROWS,), 40, dtype=torch.int64),
        "slot_ids": torch.arange(ROWS, dtype=torch.int64) % REQS,
        "block_size": BLOCK,
        "topk_idx": torch.zeros(KV_HEADS, ROWS, TOPK, dtype=torch.int32),
        "sm_scale": None,
        "page_size": 1,
        "q_scale": None,
        "k_scale": None,
        "v_scale": None,
        "hisparse_slots": None,
        "out_quant": "",
    }
    return {**arguments, **overrides}


def test_the_route_takes_sglangs_parameters():
    assert list(inspect.signature(ROUTE).parameters) == [
        "q",
        "sink",
        "k_cache",
        "v_cache",
        "req_to_token",
        "seq_lens",
        "slot_ids",
        "block_size",
        "topk_idx",
        "sm_scale",
        "page_size",
        "q_scale",
        "k_scale",
        "v_scale",
        "hisparse_slots",
        "out_quant",
    ]


@pytest.mark.parametrize(
    "overrides",
    [{}, {"sm_scale": DIM**-0.5}, {"q_scale": 1.0, "k_scale": 1, "v_scale": 1.0}, {"page_size": 0}],
    ids=["default", "default_scale", "unit_scales", "unknown_page_size"],
)
def test_sglangs_tensors_go_to_the_op_as_they_are(monkeypatch, overrides):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_decode", op)
    arguments = call(**overrides)

    output = ROUTE(**arguments)

    (sent,) = op.calls
    assert sent.keys() == {
        "q",
        "k_cache",
        "v_cache",
        "req_to_token",
        "req_pool_indices",
        "topk_indices",
        "seq_lens",
        "block_size",
    }
    for name, given in [
        ("q", "q"),
        ("k_cache", "k_cache"),
        ("v_cache", "v_cache"),
        ("req_to_token", "req_to_token"),
        ("req_pool_indices", "slot_ids"),
        ("topk_indices", "topk_idx"),
        ("seq_lens", "seq_lens"),
    ]:
        assert sent[name] is arguments[given]
    assert sent["block_size"] == BLOCK
    assert output.shape == (ROWS, HEADS, DIM)


class Nvfp4Cache:
    """A packed NVFP4 cache: not a tensor."""


@pytest.mark.parametrize(
    "overrides",
    [
        {"sink": torch.zeros(HEADS, DIM, dtype=torch.bfloat16)},
        {"k_cache": Nvfp4Cache(), "v_cache": Nvfp4Cache()},
        {"hisparse_slots": torch.zeros(KV_HEADS, ROWS, TOPK * BLOCK, dtype=torch.int64)},
        {"out_quant": "fp8"},
        {"q_scale": 0.5},
        {"k_scale": 2.0},
        {"v_scale": 0.25},
        {"sm_scale": 0.1},
        {"page_size": BLOCK},
        {"page_size": 4 * BLOCK},
    ],
    ids=[
        "sink",
        "nvfp4",
        "hisparse",
        "out_quant",
        "q_scale",
        "k_scale",
        "v_scale",
        "sm_scale",
        "page_of_a_block",
        "page_of_blocks",
    ],
)
def test_what_the_op_does_not_compute_stays_on_sglang(monkeypatch, overrides):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_decode", op)

    assert ROUTE(**call(**overrides)) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_the_ops_fallback_goes_back_to_sglang(monkeypatch):
    monkeypatch.setattr(api, "minimax_sparse_decode", Op(FallbackReason.NO_WORKLOAD))

    assert ROUTE(**call()) is FallbackReason.NO_WORKLOAD
