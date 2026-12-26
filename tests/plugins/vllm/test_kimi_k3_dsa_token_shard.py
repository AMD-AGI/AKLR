# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of Kimi-K3.1's token-sharded DSA attention (``kimi_k3_vllm_dsa_token_shard_attn``) around vLLM 0.35.0's
``MLAAttention.forward_impl``: what every rank has alike declines a step before the group is asked; a step it takes
hands the op this rank's absorbed heads of the prefill rows and vLLM's cache as record views, keeps a mixed step's
decode rows on vLLM's DCP path, and returns vLLM's output tensor."""

import sys
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard import api

WORLD, HEADS, TOPK = 8, 12, 2048
CALLEE = "vllm.model_executor.layers.attention.mla_attention.MLAAttention.forward_impl"
(FORWARD_IMPL,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)


class ROCMAiterMLASparseImpl:
    """A stand-in with the name of the impl the route takes, over vLLM's fp8_ds_mla cache, without sinks."""

    dcp_world_size = WORLD
    scale = 0.072
    kv_cache_dtype = "fp8_ds_mla"
    sinks = None

    def __init__(self):
        self.topk_indices_buffer = torch.zeros((16, TOPK), dtype=torch.int32)


def flat_kv_row_view(kv_cache, block_size):
    blocks, _, width = kv_cache.shape
    stride = kv_cache.stride(0) // width
    return kv_cache.as_strided(((blocks - 1) * stride + block_size, width), (width, 1)), stride


@pytest.fixture
def seen(monkeypatch):
    state = SimpleNamespace(calls=[], served=0, decoded=0)
    parallel_state = SimpleNamespace(
        get_dcp_group=lambda: SimpleNamespace(ranks=list(range(WORLD)), cpu_group=None)
    )
    sparse_utils = SimpleNamespace(flat_kv_row_view=flat_kv_row_view)
    for name, module in {
        "vllm": SimpleNamespace(),
        "vllm.distributed": SimpleNamespace(parallel_state=parallel_state),
        "vllm.distributed.parallel_state": parallel_state,
        "vllm.v1.attention.backends.mla.sparse_utils": sparse_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: WORLD)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # every rank on this host
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )

    def agreed(op, args, kwargs, key, cpu_group, verdicts):
        state.calls.append(kwargs)
        return None, "tests_token_shard_kernel"

    def served(op, args, kwargs, what, contract_id):
        state.served += 1

    monkeypatch.setattr(ranks, "agreed", agreed)
    monkeypatch.setattr(ranks, "served", served)
    api.forget()
    yield state
    api.forget()


def layer_and_step(state, prefill, decode=0, **changed):
    def decode_path(q, kv_cache, attn_metadata, context):
        state.decoded = context.num_decodes
        return torch.zeros((q.shape[0], HEADS, 512))

    layer = SimpleNamespace(
        impl=ROCMAiterMLASparseImpl(),
        kv_sharing_target_layer_name=None,
        kv_b_proj=SimpleNamespace(),
        W_UV_dcp=torch.zeros((WORLD * HEADS, 512, 128), dtype=torch.bfloat16),
        num_heads=HEADS,
        v_head_dim=128,
        _use_sparse_mha=lambda metadata: False,
        _prepare_mqa_query=lambda q, **kwargs: torch.zeros((q.shape[0], HEADS, 576), dtype=torch.bfloat16),
        _forward_dcp_decode=decode_path,
        _v_up_proj=lambda x, out: None,
    )
    layer.impl.topk_indices_buffer = torch.zeros((prefill + decode, TOPK), dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=prefill + decode,
        num_decode_tokens=decode,
        num_decodes=decode // 7,
        num_prefills=1,
        prefill_max_seq_len=prefill + 2048,
        shardq=None,
        cp_kv_cache_interleave_size=1,
        block_size=64,
        req_id_per_token=torch.zeros(prefill + decode, dtype=torch.int32),
        seq_lens=torch.full((1 + decode // 7,), prefill + 2048, dtype=torch.int32),
        block_table=torch.zeros((1 + decode // 7, 4), dtype=torch.int32),
    )
    for name, value in changed.items():
        target = layer if hasattr(layer, name) else metadata
        setattr(target, name, value)
    q = torch.zeros((prefill + decode, HEADS, 192), dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
    out = torch.zeros((prefill + decode, HEADS * 128), dtype=torch.bfloat16)
    return layer, q, kv_cache, metadata, out


def test_a_prefill_step_hands_the_op_its_rows_and_vllms_records(seen):
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is out
    (call,) = seen.calls
    assert seen.served == 1 and seen.decoded == 0
    assert call["q"].shape == (api.MIN_TOKENS, HEADS, 576) and call["out"].shape == (
        api.MIN_TOKENS,
        HEADS,
        128,
    )
    assert call["kv_latent"].dtype == torch.float8_e4m3fn and call["kv_latent"].stride(0) == 656
    assert call["kv_rope"].shape[1] == 64 and call["storage"] == "strided_rows"


def test_a_mixed_steps_decode_rows_keep_vllms_dcp_path(seen):
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS, decode=14)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is out
    assert seen.decoded == 2 and seen.served == 1
    assert seen.calls[0]["q"].shape[0] == api.MIN_TOKENS


def test_a_mixed_step_hands_the_op_its_prefill_requests_alone(seen):
    decode = 7
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS, decode=decode)
    metadata.req_id_per_token[decode:] = 1
    metadata.seq_lens[0] = 1 << 20
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is out
    (call,) = seen.calls
    assert call["seq_lens"].tolist() == [api.MIN_TOKENS + 2048] and call["block_table"].shape[0] == 1
    assert call["req_id"].shape == (api.MIN_TOKENS,) and not call["req_id"].any()
    assert all(call[name].data_ptr() % 16 == 0 for name in ("req_id", "seq_lens", "block_table"))


@pytest.mark.parametrize(
    "changed",
    [
        {"num_actual_tokens": api.MIN_TOKENS - 1},
        {"kv_sharing_target_layer_name": "model.layers.1.self_attn.attn"},
        {"W_UV_dcp": None},
        {"kv_b_proj": SimpleNamespace(apply_mla_absorbed_kv_b_lora=lambda *args, **kwargs: None)},
        {"prefill_max_seq_len": 1 << 20},
        {"_use_sparse_mha": lambda metadata: True},
    ],
    ids=["few_rows", "kv_sharing", "no_fused_merge", "kv_b_adapter", "long_context", "dense_prefill"],
)
def test_what_every_rank_has_alike_declines_before_the_group(seen, changed):
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS, **changed)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.OUT_OF_CONTRACT
    assert seen.calls == [] and seen.served == 0


@pytest.mark.parametrize(
    "changed",
    [
        {"kv_cache_dtype": "fp8"},
        {"kv_cache_dtype": "auto"},
        {"sinks": torch.zeros(HEADS)},
        {"use_hisparse": True},
    ],
    ids=["plain_fp8_rows", "bf16_rows", "sinks", "hisparse"],
)
def test_what_vllm_036_builds_the_impl_with_under_dcp_besides_fp8_ds_mla_is_vllms(seen, changed):
    """vLLM 0.35.0 built the sparse impl under DCP only over fp8_ds_mla without sinks; 0.36.0 also over plain
    576-wide rows (its LSE-merge DCP path), with sinks, and with HiSparse: none is the op's records or attention."""
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
    for name, value in changed.items():
        setattr(layer.impl, name, value)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.OUT_OF_CONTRACT
    assert seen.calls == [] and seen.served == 0


def test_a_graph_capture_is_vllms(seen, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.OUT_OF_CONTRACT
    assert seen.calls == []


@pytest.mark.parametrize("profile", [True, False], ids=["profile_run", "output_quant"])
def test_a_profile_run_or_an_output_quant_is_vllms(seen, profile):
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
    scale = None if profile else torch.ones(1)
    got = FORWARD_IMPL(layer, q, None, None, kv_cache, None if profile else metadata, out, scale)
    assert got is FallbackReason.OUT_OF_CONTRACT and seen.calls == []


def test_a_micro_batched_step_is_vllms(seen, monkeypatch):
    context = SimpleNamespace(
        get_forward_context=lambda: SimpleNamespace(ubatch_slices=[0, 1]),
        is_forward_context_available=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "vllm.forward_context", context)
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.OUT_OF_CONTRACT
    assert seen.calls == []


def test_ranks_out_of_the_default_groups_order_are_vllms(seen, monkeypatch):
    group = SimpleNamespace(ranks=list(reversed(range(WORLD))), cpu_group=None)
    monkeypatch.setattr(sys.modules["vllm.distributed.parallel_state"], "get_dcp_group", lambda: group)
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.OUT_OF_CONTRACT
    assert seen.calls == []


def test_ranks_on_more_than_one_host_are_vllms(seen, monkeypatch):
    """The op maps its peers' memory over HIP IPC: a group across hosts is vLLM's, agreed once."""
    gathered = []

    def all_gather_object(out, obj, group=None):
        gathered.append(obj)
        out[:] = [f"host{rank // 4}" for rank in range(len(out))]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    for _ in range(2):
        layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS)
        assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.OUT_OF_CONTRACT
    assert seen.calls == [] and len(gathered) == 1


def test_the_groups_verdict_hands_the_step_back_untouched(seen, monkeypatch):
    monkeypatch.setattr(ranks, "agreed", lambda *args: (FallbackReason.NOT_MEASURED, None))
    layer, q, kv_cache, metadata, out = layer_and_step(seen, api.MIN_TOKENS, decode=14)
    out.fill_(3.0)
    assert FORWARD_IMPL(layer, q, None, None, kv_cache, metadata, out) is FallbackReason.NOT_MEASURED
    assert seen.decoded == 0 and seen.served == 0 and bool((out == 3.0).all())
