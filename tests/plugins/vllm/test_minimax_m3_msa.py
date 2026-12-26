# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MSA attention on vLLM (MiniMaxM3SparseAttention._run_attention) to AKLR's minimax_m3_msa_decode and
minimax_m3_msa_prefill: what the route hands each op, which calls stay vLLM's, and how a step whose one segment the op
declines runs vLLM's own calls for that segment alone."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.msa import api
from aklr.plugins.vllm.models.minimax_m3.msa.contract import MINIMAX_M3_MSA_DECODE, MINIMAX_M3_MSA_PREFILL

CALLEE = "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention._run_attention"
(RUN_ATTENTION,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
LAYER = "model.layers.3.self_attn.attn"
INDEX = f"{LAYER}.indexer"
HEADS, DIM, TOKENS, WIDTH = 16, 128, 32, 4
FP8 = torch.float8_e4m3fn


class Op:
    """An op as the route sees it: its calls recorded, each answered as ``reason`` says (None: served)."""

    def __init__(self, reason=None):
        self.reason, self.asked, self.calls = reason, [], []

    def fallback_reason(self, **call):
        self.asked.append(call)
        return self.reason

    def __call__(self, **call):
        self.calls.append(call)
        return self.reason if self.reason is not None else (call["out"], call["topk_ids"])


class VllmCalls:
    """vLLM's own calls the route makes for a segment the op declines, by name."""

    def __init__(self):
        self.calls = []

    def record(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))

    def names(self):
        return [name for name, _, _ in self.calls]


def step(n_decode_requests=2, query_len=4, prefill_rows=(5, 3)):
    """A layer of MiniMax-M3 at TP4 on vLLM's AITER sparse attend and a step's metadata, vLLM's tensors: the decode
    requests' rows first, then the prefill requests'; the KV views of one shuffled page-16 buffer."""
    gen = torch.Generator().manual_seed(0)
    nd = n_decode_requests * query_len
    n = nd + sum(prefill_rows)
    n_prefills = len(prefill_rows)
    kv = torch.randn(6, 2, 128, 128, generator=gen).to(FP8)  # 6 blocks, both sides of each
    k_cache, v_cache = kv.view(96, 1, 8, 16, 16), kv.view(96, 1, 1, 128, 16)[8:]
    table = torch.randint(0, 6, (n_decode_requests + n_prefills, WIDTH), dtype=torch.int32, generator=gen)
    index_table = torch.randint(0, 8, table.shape, dtype=torch.int32, generator=gen)
    seq_lens = torch.tensor(
        [*(300 - 100 * i for i in range(n_decode_requests)), *(r + 7 for r in prefill_rows)]
    )
    seq_lens = seq_lens.to(torch.int32)
    starts = torch.tensor([0, *torch.tensor(prefill_rows).cumsum(0).tolist()], dtype=torch.int32)
    decode = SimpleNamespace(
        block_table=table[:n_decode_requests],
        seq_lens=seq_lens[:n_decode_requests],
        decode_query_len=query_len,
        page16_block_table=table[:n_decode_requests] * 2,
    )
    prefill = SimpleNamespace(
        block_table=table[n_decode_requests:],
        seq_lens=seq_lens[n_decode_requests:],
        cu_seqlens_q=starts,
        query_req_id=torch.zeros(n - nd, dtype=torch.int32),
        query_abs_pos=torch.zeros(n - nd, dtype=torch.int32),
        page16_block_table=table[n_decode_requests:] * 2,
    )
    split = {"num_decode_tokens": nd, "num_actual_tokens": n}
    main = SimpleNamespace(
        num_decodes=n_decode_requests if nd else 0,
        num_prefills=n_prefills,
        decode=decode if nd else None,
        prefill=prefill if n_prefills else None,
        **split,
    )
    index = SimpleNamespace(
        decode=SimpleNamespace(block_table=index_table[:n_decode_requests]),
        prefill=SimpleNamespace(block_table=index_table[n_decode_requests:]),
        prefill_num_valid_pages=torch.ones(n - nd, dtype=torch.int32),
        prefill_row_req_id=torch.zeros(n - nd, dtype=torch.int32),
        prefill_kv_lens=torch.ones(n - nd, dtype=torch.int32),
        **split,
    )
    vllm = VllmCalls()
    index_cache = SimpleNamespace(prefix=INDEX, kv_cache=torch.randn(8, 128, DIM, generator=gen).to(FP8))
    indexer_impl = SimpleNamespace(
        index_cache=index_cache,
        num_index_heads=1,
        index_head_dim=DIM,
        topk_blocks=16,
        block_size=128,
        init_blocks=0,
        local_blocks=1,
        score_type="max",
        _table_rows=lambda lo, hi: (
            torch.zeros(hi - lo, 128, dtype=torch.int32),
            torch.zeros(hi - lo, dtype=torch.int32),
        ),
        _decode=vllm.record("indexer decode"),
        _prefill=vllm.record("indexer prefill"),
    )
    k_scale, v_scale = torch.tensor(0.5), torch.tensor(2.0)
    layer = SimpleNamespace(
        layer_name=LAYER,
        indexer=SimpleNamespace(impl=indexer_impl, index_cache=index_cache),
        impl=SimpleNamespace(
            num_heads=HEADS, head_size=DIM, num_kv_heads=1, scale=DIM**-0.5, use_fp8_kv=True
        ),
        skip_index_topk=False,
        use_aiter_sparse_pa=True,
        indexer_emits_table=True,
        indexer_cp=False,
        sparse_bt_buffer=torch.zeros(TOKENS, 128, dtype=torch.int32),
        topk_indices_buffer=torch.zeros(1, TOKENS, 16, dtype=torch.int32),
        _k_scale=k_scale,
        _v_scale=v_scale,
        get_aiter_sparse_pa_kv_cache=lambda: (k_cache, v_cache),
    )
    context = SimpleNamespace(
        attn_metadata={LAYER: main, INDEX: index},
        cudagraph_runtime_mode=SimpleNamespace(name="FULL"),
        no_compile_layers={LAYER: layer},
    )
    tensors = {
        "query": torch.randn(TOKENS, HEADS * DIM, generator=gen).bfloat16(),
        "index_query": torch.randn(TOKENS, DIM, generator=gen).to(FP8),
        "output": torch.zeros(TOKENS, HEADS * DIM, dtype=torch.bfloat16),
    }
    vllm.scales = (k_scale, v_scale)
    return layer, context, tensors, vllm


@pytest.fixture
def vllm_modules(monkeypatch):
    """vLLM's forward context and its sparse attend functions, as the route imports them."""

    def install(context, vllm):
        forward_context = ModuleType("vllm.forward_context")
        forward_context.get_forward_context = lambda: context
        sparse_pa = ModuleType("vllm.models.minimax_m3.amd.ops.sparse_pa")
        sparse_pa.minimax_m3_sparse_attn_decode_aiter = vllm.record("attend decode")
        sparse_pa.minimax_m3_sparse_attn_prefill_aiter = vllm.record("attend prefill")
        for name in ("vllm", "vllm.models", "vllm.models.minimax_m3", "vllm.models.minimax_m3.amd"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        monkeypatch.setitem(
            sys.modules, "vllm.models.minimax_m3.amd.ops", ModuleType("vllm.models.minimax_m3.amd.ops")
        )
        monkeypatch.setitem(sys.modules, sparse_pa.__name__, sparse_pa)
        monkeypatch.setitem(sys.modules, forward_context.__name__, forward_context)

    return install


@pytest.fixture
def ops(monkeypatch):
    """Both ops stood in, served unless a test says otherwise."""
    decode, prefill = Op(), Op()
    monkeypatch.setattr(api, "minimax_m3_msa_decode", decode)
    monkeypatch.setattr(api, "minimax_m3_msa_prefill", prefill)
    return decode, prefill


def test_the_route_is_declared_on_vllm_0_35():
    (declared,) = (declared for declared in hook.routes() if declared.callee == CALLEE)
    assert declared.caller == "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention.forward"
    assert declared.versions == ("0.35.0", "0.36.0")


def test_the_route_takes_vllms_parameters():
    # vLLM 0.35.0's MiniMaxM3SparseAttention._run_attention
    assert list(inspect.signature(RUN_ATTENTION).parameters) == [
        "self",
        "query",
        "index_query",
        "output",
        "out_q",
        "out_scale",
    ]


def test_a_decode_step_hands_the_op_views_of_vllms_tensors(ops, vllm_modules):
    """No copy: the step's decode rows of the query, index query and output, vLLM's caches and tables, the scales as
    one-element views, the shared top-k buffer's rows; vLLM's output returned, none of its own calls made."""
    layer, context, tensors, vllm = step(prefill_rows=())
    vllm_modules(context, vllm)
    decode, prefill = ops
    result = RUN_ATTENTION(layer, **tensors)
    assert result is tensors["output"]
    assert prefill.asked == [] and vllm.calls == []
    (call,) = decode.calls
    main = context.attn_metadata[LAYER]
    assert call["q"].shape == (8, HEADS, DIM) and call["q"].data_ptr() == tensors["query"].data_ptr()
    assert call["out"].shape == (8, HEADS, DIM) and call["out"].data_ptr() == tensors["output"].data_ptr()
    assert (
        call["index_q"].shape == (8, DIM) and call["index_q"].data_ptr() == tensors["index_query"].data_ptr()
    )
    assert call["index_k_cache"] is layer.indexer.impl.index_cache.kv_cache
    k_cache, v_cache = layer.get_aiter_sparse_pa_kv_cache()
    assert call["k_cache"] is k_cache and call["v_cache"] is v_cache
    assert call["block_table"] is main.decode.block_table and call["seq_lens"] is main.decode.seq_lens
    assert call["index_block_table"] is context.attn_metadata[INDEX].decode.block_table
    assert call["query_len"] == 4 and call["sm_scale"] == DIM**-0.5
    k_scale, v_scale = vllm.scales
    assert call["k_scale"].shape == (1,) and call["k_scale"].data_ptr() == k_scale.data_ptr()
    assert call["v_scale"].shape == (1,) and call["v_scale"].data_ptr() == v_scale.data_ptr()
    assert call["topk_ids"].shape == (8, 16)
    assert call["topk_ids"].data_ptr() == layer.topk_indices_buffer.data_ptr()


@pytest.mark.parametrize(
    ("contract", "prefill_rows"),
    [(MINIMAX_M3_MSA_DECODE, ()), (MINIMAX_M3_MSA_PREFILL, (5, 3))],
    ids=["decode", "prefill"],
)
def test_each_segments_operands_are_a_point_of_its_contract(ops, vllm_modules, contract, prefill_rows):
    """vLLM's tensors as the route hands them over key a Point: their shapes, dtypes and strides are the contract's."""
    layer, context, tensors, vllm = step(
        n_decode_requests=0 if prefill_rows else 2, prefill_rows=prefill_rows
    )
    vllm_modules(context, vllm)
    RUN_ATTENTION(layer, **tensors)
    (call,) = ops[1 if prefill_rows else 0].calls
    fast_key = FastKeyFnGenerator(FastKeyCodec.from_contract(contract), torch.device("cpu")).generate()
    assert fast_key(call) is not None


def test_a_prefill_hands_the_op_vllms_offsets_and_lengths(ops, vllm_modules):
    layer, context, tensors, vllm = step()
    vllm_modules(context, vllm)
    RUN_ATTENTION(layer, **tensors)
    (call,) = ops[1].calls
    prefill = context.attn_metadata[LAYER].prefill
    assert call["query_start"] is prefill.cu_seqlens_q and call["seq_lens"] is prefill.seq_lens
    assert call["q"].shape == (8, HEADS, DIM) and call["q"].data_ptr() == tensors["query"][8].data_ptr()
    assert call["topk_ids"].data_ptr() == layer.topk_indices_buffer[0, 8].data_ptr()
    assert call["index_block_table"] is context.attn_metadata[INDEX].prefill.block_table


def with_out_q(layer, context, tensors):
    tensors["out_q"] = torch.empty(1)


def setting(name, value):
    return lambda layer, context, tensors: setattr(layer, name, value)


def reusing_layer(layer, context, tensors):
    # vLLM 0.35.0 builds a layer that reuses another's selection without an indexer
    layer.skip_index_topk, layer.indexer = True, None


def another_layer_reuses(layer, context, tensors):
    context.no_compile_layers = {**context.no_compile_layers, "other": SimpleNamespace(skip_index_topk=True)}


@pytest.mark.parametrize(
    "change",
    [
        with_out_q,
        reusing_layer,
        setting("use_aiter_sparse_pa", False),
        setting("indexer_emits_table", False),
        setting("indexer_cp", True),
        lambda layer, context, tensors: setattr(layer.impl, "num_kv_heads", 2),
        lambda layer, context, tensors: setattr(layer.impl, "use_fp8_kv", False),
        lambda layer, context, tensors: setattr(layer.indexer.impl, "local_blocks", 2),
        lambda layer, context, tensors: setattr(context, "attn_metadata", None),
        lambda layer, context, tensors: setattr(
            context, "cudagraph_runtime_mode", SimpleNamespace(name="PIECEWISE")
        ),
        another_layer_reuses,
    ],
    ids=[
        "mxfp8_output",
        "reusing_layer",
        "not_aiter_attend",
        "no_emitted_table",
        "indexer_cp",
        "two_kv_heads",
        "bf16_kv",
        "two_local_blocks",
        "profiling_run",
        "piecewise_graph",
        "another_layer_reuses",
    ],
)
def test_what_no_contract_states_stays_vllms(ops, vllm_modules, change):
    layer, context, tensors, vllm = step()
    vllm_modules(context, vllm)
    change(layer, context, tensors)
    assert RUN_ATTENTION(layer, **tensors) is FallbackReason.OUT_OF_CONTRACT
    assert [op.asked + op.calls for op in ops] == [[], []] and vllm.calls == []


def test_a_step_neither_op_serves_is_vllms_whole(ops, vllm_modules):
    layer, context, tensors, vllm = step()
    vllm_modules(context, vllm)
    for op in ops:
        op.reason = FallbackReason.NO_WORKLOAD
    assert RUN_ATTENTION(layer, **tensors) is FallbackReason.NO_WORKLOAD
    assert [op.calls for op in ops] == [[], []] and vllm.calls == []


@pytest.mark.parametrize("declined", ["decode", "prefill"])
def test_the_segment_the_op_declines_runs_vllms_calls_for_its_rows(ops, vllm_modules, declined):
    """A mixed step whose other segment the op serves: vLLM's indexer and attend run for the declined segment's rows
    alone, into the same output and top-k buffer."""
    layer, context, tensors, vllm = step()
    vllm_modules(context, vllm)
    decode, prefill = ops
    (decode if declined == "decode" else prefill).reason = FallbackReason.NO_WORKLOAD
    assert RUN_ATTENTION(layer, **tensors) is tensors["output"]
    assert vllm.names() == [f"indexer {declined}", f"attend {declined}"]
    served = prefill if declined == "decode" else decode
    assert len(served.calls) == 1
    (_, (q, *_), kwargs) = vllm.calls[1]
    rows = slice(0, 8) if declined == "decode" else slice(8, 16)
    assert q.shape == (8, HEADS, DIM) and q.data_ptr() == tensors["query"][rows.start].data_ptr()
    assert (kwargs["k_scale"], kwargs["v_scale"]) == vllm.scales
