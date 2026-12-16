# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of the MLA KV write (MLATokenToKVPool._write_mla_kv_buffer, sglang 1.0.0) on stand-ins of sglang's
runtime context and of its pool: which writes reach dsa_kv_store_fp8, at which DCP span and rank, and which stay
with sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_backend import api

ROUTES = {declared.target: declared.route for declared in hook.routes()}
WRITE = ROUTES["sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer"]
TOKENS, SLOTS, ROW_BYTES = 5, 16, 656


class Op:
    """dsa_kv_store_fp8's api: records its calls, returns ``result``."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


@pytest.fixture
def op(monkeypatch):
    """The op taking every call, sglang's runtime context with this rank 5 of the attention DCP group."""
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: SimpleNamespace(attn_dcp_rank=5)
    monkeypatch.setitem(sys.modules, context.__name__, context)
    store = Op()
    monkeypatch.setattr(api, "dsa_kv_store_fp8", store)
    return store


def pool(span=8, **changed):
    """Kimi-K3.1's MLATokenToKVPool as the route reads it: fp8_ds_mla rows with power-of-two scales, written over
    a DCP span of ``span`` ranks; ``changed`` replaces what the route reads."""
    return SimpleNamespace(
        **{"dsa_kv_cache_store_fp8": True, "kv_scale_ue8m0": True, "_write_loc_dcp_span": span, **changed}
    )


def write(layer, k_nope=None, k_rope=None, loc=None, dst=None):
    """The route's call of a decode's KV write: [tokens, 512] and [tokens, 64] bf16 rows, int64 slots, the layer's
    KV rows of 656 bytes."""
    k_nope = torch.zeros(TOKENS, 512, dtype=torch.bfloat16) if k_nope is None else k_nope
    k_rope = torch.zeros(TOKENS, 64, dtype=torch.bfloat16) if k_rope is None else k_rope
    loc = torch.arange(1, TOKENS + 1) if loc is None else loc
    dst = torch.zeros(SLOTS, ROW_BYTES, dtype=torch.uint8) if dst is None else dst
    return WRITE(layer, dst, loc, k_nope, k_rope)


@pytest.mark.parametrize(("span", "rank"), [(8, 5), (1, 0)], ids=["dcp8", "no_dcp"])
def test_a_write_of_kimi_k31s_rows_is_the_op_at_this_ranks_place_in_the_span(op, span, rank):
    """Served: nothing returned, as sglang's; the op on [tokens, 1, width] rows (dense ones too as strided rows), the
    span and, over more than one rank, this rank; the layer's rows 656 bytes each."""
    assert write(pool(span)) is None
    (call,) = op.calls
    assert call["k_nope"].shape == (TOKENS, 1, 512) and call["k_rope"].shape == (TOKENS, 1, 64)
    assert (call["cp_world_size"], call["rank"], call["storage"]) == (span, rank, "strided_rows")
    assert call["kv_buffer"].shape == (SLOTS, ROW_BYTES)


def test_rows_of_a_wider_projection_are_the_ops_strided_rows(op):
    """sglang hands the key's parts as columns of the projection's rows: the op takes them where they are."""
    projection = torch.zeros(TOKENS, 1, 576, dtype=torch.bfloat16)
    assert write(pool(), k_nope=projection[..., :512], k_rope=projection[..., 512:]) is None
    (call,) = op.calls
    assert call["storage"] == "strided_rows" and call["k_nope"].stride(0) == 576


# what keeps the write with sglang, each named for the setup
ELSEWHERE = {
    "raw_fp8_layout": dict(layer=pool(dsa_kv_cache_store_fp8=False)),
    "scales_not_powers_of_two": dict(layer=pool(kv_scale_ue8m0=False)),
    "no_rope_tensor": dict(k_rope=SimpleNamespace()),
    "bf16_rows": dict(dst=torch.zeros(SLOTS, ROW_BYTES // 2, dtype=torch.bfloat16)),
    "another_row_size": dict(dst=torch.zeros(SLOTS, 640, dtype=torch.uint8)),
}


@pytest.mark.parametrize("call", ELSEWHERE.values(), ids=list(ELSEWHERE))
def test_a_write_sglang_makes_another_way_stays_with_sglang(op, call):
    call = dict(call)
    layer = call.pop("layer", pool())
    assert write(layer, **call) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_a_write_the_op_declines_goes_back_to_sglang_with_its_reason(op):
    op.result = FallbackReason.NO_WORKLOAD
    assert write(pool()) is FallbackReason.NO_WORKLOAD
