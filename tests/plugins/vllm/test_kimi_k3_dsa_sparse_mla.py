# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA sparse MLA on vLLM 0.35.0 to AKLR's kimi_k3_vllm_dsa_sparse_mla: which forward_mqa calls the
route takes, that every other call goes back to vLLM before any tensor is made, and what the route hands over."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla import api

CALLEE = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse.ROCMAiterMLASparseImpl.forward_mqa"
(FORWARD_MQA,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TOKENS, TOPK, BLOCKS, BLOCK_SIZE, BLOCK_ROWS, RECORD = 3, 32, 4, 2, 5, 656


@pytest.fixture
def op(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return "out", "lse"

    monkeypatch.setattr(api, "kimi_k3_vllm_dsa_sparse_mla", fake)
    return calls


@pytest.fixture
def no_allocation(monkeypatch):
    """Once called, every torch factory the route could reach raises for the rest of the test."""

    def made(*args, **kwargs):
        raise AssertionError("the route made a tensor")

    def forbid():
        for name in ("empty", "empty_like", "zeros", "zeros_like", "full", "full_like", "ones", "arange"):
            monkeypatch.setattr(torch, name, made)

    return forbid


def k31_call(**changes):
    """A Kimi-K3.1 mixed step on one rank of DCP8, its pool's blocks BLOCK_ROWS rows apart, with ``changes`` to the
    impl's attributes (``heads`` for the gathered query's)."""
    heads = changes.pop("heads", api.HEADS)
    pool = torch.zeros(BLOCKS, BLOCK_ROWS, RECORD, dtype=torch.uint8)[:, :BLOCK_SIZE]
    impl = SimpleNamespace(
        dcp_world_size=8,
        dcp_rank=3,
        kv_cache_dtype="fp8_ds_mla",
        sinks=None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        topk_indices_buffer=torch.zeros(TOKENS + 2, TOPK, dtype=torch.int32),
        scale=0.125,
    )
    for name, value in changes.items():
        setattr(impl, name, value)
    metadata = SimpleNamespace(
        num_prefills=1,
        shardq=None,
        attn_out_dtype=torch.bfloat16,
        topk_tokens=TOPK,
        block_table=torch.zeros(2, 3, dtype=torch.int32),
        req_id_per_token=torch.zeros(TOKENS + 2, dtype=torch.int32),
        block_size=BLOCK_SIZE,
        cp_kv_cache_interleave_size=1,
    )
    q = torch.zeros(TOKENS, heads, 576, dtype=torch.bfloat16)
    return impl, q, pool, metadata


@pytest.mark.parametrize(
    "changes",
    [
        {"heads": 16},
        {"heads": 128},
        {"kv_cache_dtype": "fp8"},
        {"kv_cache_dtype": "auto"},
        {"dcp_world_size": 1},
        {"sinks": "a sink"},
        {"qk_rope_head_dim": 0},
    ],
    ids=["16_heads", "128_heads", "fp8_cache", "bf16_cache", "no_dcp", "sinks", "no_rope"],
)
def test_another_model_goes_back_to_vllm_before_any_tensor_is_made(op, no_allocation, changes):
    impl, q, pool, metadata = k31_call(**changes)
    no_allocation()
    assert FORWARD_MQA(impl, q, pool, metadata, None) is FallbackReason.OUT_OF_CONTRACT
    assert op == []


def test_a_decode_only_step_goes_back_to_vllm(op, no_allocation):
    impl, q, pool, metadata = k31_call()
    metadata.num_prefills = 0
    no_allocation()
    assert FORWARD_MQA(impl, q, pool, metadata, None) is FallbackReason.OUT_OF_CONTRACT
    assert op == []


def test_a_k31_mixed_step_hands_the_pool_as_views_and_lets_the_op_allocate(op, no_allocation):
    impl, q, pool, metadata = k31_call()
    no_allocation()
    assert FORWARD_MQA(impl, q, pool, metadata, None) == ("out", "lse")
    ((args, kwargs),) = op
    latent, scales, rope = args[1:4]
    rows = (BLOCKS - 1) * BLOCK_ROWS + BLOCK_SIZE
    assert args[0] is q
    assert (latent.shape, latent.stride(), latent.dtype) == ((rows, 512), (RECORD, 1), torch.float8_e4m3fn)
    assert (scales.shape, scales.stride(), scales.dtype) == ((rows, 4), (RECORD // 4, 1), torch.float32)
    assert (rope.shape, rope.stride(), rope.dtype) == ((rows, 64), (RECORD // 2, 1), torch.bfloat16)
    base = pool.data_ptr()
    assert (latent.data_ptr(), scales.data_ptr(), rope.data_ptr()) == (base, base + 512, base + 528)
    assert args[4].shape == (TOKENS, TOPK) and args[5].shape == (TOKENS,)
    assert args[6] is metadata.block_table
    assert kwargs == dict(
        dcp_size=8,
        cp_interleave=1,
        storage="strided_rows",
        dcp_rank=3,
        block_size=BLOCK_SIZE,
        block_stride=BLOCK_ROWS,
        sm_scale=0.125,
    )
