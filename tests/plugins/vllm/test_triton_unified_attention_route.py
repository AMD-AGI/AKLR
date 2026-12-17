# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's TRITON_ATTN call (``unified_attention``) reaches triton_unified_attention only where the op takes it (CPU):
the calls the route declines, the call it forwards (descales as one element, the split-pages layout), and vLLM's
batch-invariant mode, where vLLM never launches split-K."""

import sys
from enum import IntEnum
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.triton_unified_attention import api

# importing the api module declares its route
ROUTE = {declared.callee: declared.route for declared in hook.routes()}[
    "vllm.v1.attention.backends.triton_attn.unified_attention"
]
FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16


class KVQuantMode(IntEnum):  # vLLM's, as the route reads it
    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3


def make_call(q_dtype=FP8, **overrides):
    """What vLLM's TritonAttentionImpl.forward passes for a draft block: an FP8 query over an FP8 cache, the K and V
    halves of one cache, k's and v's descales expanded to [requests, KV heads]."""
    cache = torch.zeros(4, 2, 128, 1, 128).to(q_dtype)
    fp8 = q_dtype == FP8
    call = {
        "q": torch.zeros(14, 16, 128).to(q_dtype),
        "k": cache[:, 0],
        "v": cache[:, 1],
        "out": torch.empty(14, 16, 128, dtype=BF16),
        "cu_seqlens_q": torch.tensor([0, 7, 14], dtype=torch.int32),
        "max_seqlen_q": 7,
        "seqused_k": torch.tensor([300, 500], dtype=torch.int32),
        "max_seqlen_k": 9216,
        "softmax_scale": 0.0883883,
        "causal": False,
        "window_size": (4095, 0),
        "block_table": torch.zeros(2, 72, dtype=torch.int32),
        "softcap": 0.0,
        "q_descale": torch.tensor([0.5]) if fp8 else None,
        "k_descale": torch.tensor([[0.25], [0.125]]).expand(2, 1) if fp8 else None,
        "v_descale": torch.tensor([[2.0], [4.0]]).expand(2, 1) if fp8 else None,
        "kv_quant_mode": KVQuantMode.FP8_PER_TENSOR if fp8 else KVQuantMode.NONE,
    }
    return call | overrides


@pytest.fixture
def op(monkeypatch):
    """The op's api function as the route calls it (the contract's signature): records the call by parameter name,
    serves it (returns ``out``) unless ``reason`` is set."""

    recorder = SimpleNamespace(calls=[], reason=None)

    def fake(
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k,
        block_table,
        softmax_scale,
        max_seqlen_q,
        window_size=(-1, -1),
        causal=True,
        kv_cache_storage="row_major",
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        out_dtype=None,
        out=None,
    ):
        recorder.calls.append(dict(locals()))
        return recorder.reason if recorder.reason is not None else out

    monkeypatch.setattr(api, "triton_unified_attention", fake)
    return recorder


@pytest.fixture
def no_batch_invariance(monkeypatch):
    """A vLLM whose batch-invariant mode is off."""
    vllm = ModuleType("vllm")
    vllm.envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    return vllm.envs


DECLINES = {
    "causal_is_a_tensor": {"causal": torch.tensor(False)},
    "alibi": {"alibi_slopes": torch.zeros(16)},
    "fused_output_quantizer": {"output_scale": torch.ones(1)},
    "qq_bias": {"qq_bias": torch.zeros(7, 7)},
    "sinks": {"sinks": torch.zeros(16)},
    "mm_prefix": {"mm_prefix_range": torch.zeros(2, 1, 2, dtype=torch.int32)},
    "rswa_prefix": {"rswa_prefix_lens": torch.zeros(2, dtype=torch.int32)},
    "rswa_window": {"rswa_window": 64},
    "k_scale_cache": {"k_scale_cache": torch.zeros(1)},
    "v_scale_cache": {"v_scale_cache": torch.zeros(1)},
    "chunked": {"chunk_lookback": 0},
    "tensor_descriptors": {"use_td": True},
    "mm_prefix_clamp": {"mm_prefix_clamp_sliding_window": True},
    "soft_cap": {"softcap": 30.0},
    "no_new_tokens": {"max_seqlen_q": 0},
    "nine_new_tokens": {"max_seqlen_q": 9},
    "query_not_3d": {"q": torch.zeros(14, 2048).to(FP8)},
    "cache_not_4d": {"k": torch.zeros(4, 128, 128).to(FP8)},
    "cache_dtype_not_the_querys": {"k": torch.zeros(4, 128, 1, 128, dtype=BF16)},
    "values_dtype_not_the_querys": {"v": torch.zeros(4, 128, 1, 128, dtype=BF16)},
    "per_token_head_int8": {"kv_quant_mode": KVQuantMode.INT8_PER_TOKEN_HEAD},
    "per_token_head_fp8": {"kv_quant_mode": KVQuantMode.FP8_PER_TOKEN_HEAD},
    "fp8_cache_without_k_descale": {"k_descale": None},
    "fp8_cache_without_v_descale": {"v_descale": None},
    "fp8_query_without_q_descale": {"q_descale": None},
}


@pytest.mark.parametrize("name", DECLINES)
def test_a_call_the_op_does_not_take_stays_vllms(op, no_batch_invariance, name):
    assert ROUTE(**make_call(**DECLINES[name])) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


@pytest.mark.parametrize("q_dtype", [BF16, torch.float16], ids=["bf16", "fp16"])
def test_a_cache_in_the_querys_dtype_without_descales_is_taken(op, no_batch_invariance, q_dtype):
    call = make_call(q_dtype)
    assert ROUTE(**call) is None
    (forwarded,) = op.calls
    assert forwarded["q_descale"] is forwarded["k_descale"] is forwarded["v_descale"] is None
    assert forwarded["q"] is call["q"] and forwarded["k"] is call["k"] and forwarded["v"] is call["v"]


@pytest.mark.parametrize("mode", [None, 0, 1, KVQuantMode.NONE, KVQuantMode.FP8_PER_TENSOR])
def test_vllms_quantization_modes_none_and_fp8_per_tensor_are_taken(op, no_batch_invariance, mode):
    assert ROUTE(**make_call(kv_quant_mode=mode)) is None
    assert len(op.calls) == 1


def test_the_forwarded_call_has_one_descale_each_and_the_split_pages_layout(op, no_batch_invariance):
    call = make_call()
    assert ROUTE(**call) is None
    (forwarded,) = op.calls
    # vLLM expands k's and v's descales to [requests, KV heads]: the route hands the op the one element its kernel
    # reads (the first), a (1,) tensor, as the contract's descales are
    for name, expected in (("q_descale", 0.5), ("k_descale", 0.25), ("v_descale", 2.0)):
        assert forwarded[name].shape == (1,) and forwarded[name].item() == expected
    assert forwarded["kv_cache_storage"] == "kv_split_pages"
    assert forwarded["softcap"] == 0.0
    assert forwarded["window_size"] == (4095, 0) and isinstance(forwarded["window_size"], tuple)
    assert forwarded["causal"] is False
    assert forwarded["max_seqlen_q"] == 7
    assert forwarded["out"] is call["out"] and forwarded["out_dtype"] == BF16
    assert forwarded["cu_seqlens_q"] is call["cu_seqlens_q"] and forwarded["seqused_k"] is call["seqused_k"]
    assert (
        forwarded["block_table"] is call["block_table"]
        and forwarded["softmax_scale"] == call["softmax_scale"]
    )


def test_the_window_comes_as_a_tuple_whatever_vllm_hands(op, no_batch_invariance):
    assert ROUTE(**make_call(window_size=[-1, -1])) is None
    assert op.calls[0]["window_size"] == (-1, -1)


@pytest.mark.parametrize("reason", [FallbackReason.NO_WORKLOAD, FallbackReason.NOT_WARMED])
def test_a_fallback_of_the_op_is_returned_so_vllm_runs_its_own(op, no_batch_invariance, reason):
    op.reason = reason
    assert ROUTE(**make_call()) is reason
    assert len(op.calls) == 1


@pytest.mark.parametrize("flag", [True, False])
def test_vllms_batch_invariant_mode_stays_vllms(op, monkeypatch, flag):
    """Under VLLM_BATCH_INVARIANT vLLM's unified_attention never takes its split-K launch, so a request's output does
    not depend on the others in the batch; this op's segment count follows the batch size: the op does not run."""
    vllm = ModuleType("vllm")
    vllm.envs = SimpleNamespace(VLLM_BATCH_INVARIANT=flag)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    result = ROUTE(**make_call())
    assert (result is FallbackReason.OUT_OF_CONTRACT) is flag
    assert len(op.calls) == (0 if flag else 1)
