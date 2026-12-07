# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP query all-gather route on CPU, with stand-ins for vLLM's DCP and TP groups: the TP group's gather it
asks for is laid out as the DCP group's all_gather(dim=1), byte for byte (bf16 and fp8 queries); what it does not
take goes back to vLLM, a TP gather of another shape too.

The route compares its first eager call in a process with the DCP group's own gather and reads AKLR_DISABLE once:
a gather that differs, or the variable, turns it off for the process, so neither is run here."""

import sys
import types

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers import dcp
from aklr.plugins.vllm.models.kimi_k3.dsa_back import api as dsa_back
from aklr.plugins.vllm.models.kimi_k3.dsa_mid import api as dsa_mid
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import KIMI_K3_FP4_INDEXER_DECODE
from aklr.plugins.vllm.models.kimi_k3.indexer_decode_meta import api as indexer_meta
from tests.op_case import OpCase

CALLEE = "vllm.distributed.parallel_state.GroupCoordinator.all_gather"
(GATHER,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
assert GATHER.__module__ == dcp.__name__

W, M, H, D = 8, 10, 12, 576


class Gather:
    """A group's all_gather along a dim over every rank's input, as vLLM's communicators return it; ``calls`` counts
    them."""

    def __init__(self, ranks_inputs):
        self.ranks_inputs = ranks_inputs
        self.calls = 0

    def all_gather(self, input_, dim):
        self.calls += 1
        return torch.cat([x.contiguous().view(input_.dtype) for x in self.ranks_inputs], dim=dim)


def groups_of(monkeypatch, ranks_inputs, dcp_inputs=None, capturing=False):
    """(the DCP group, the TP group): the DCP group's own communicator gathers ``dcp_inputs`` (default: the same),
    the TP group's, with vLLM's aiter gather on, ``ranks_inputs``."""
    dcp_group = types.SimpleNamespace(
        world_size=W,
        ranks=list(range(W)),
        device_group=None,
        device_communicator=Gather(dcp_inputs or ranks_inputs),
    )
    gather = Gather(ranks_inputs)
    tp_group = types.SimpleNamespace(
        world_size=W,
        ranks=list(range(W)),
        device_communicator=types.SimpleNamespace(use_aiter_tp_all_gather=True),
        all_gather=gather.all_gather,
        gather=gather,
    )
    state = types.ModuleType("vllm.distributed.parallel_state")
    state.get_dcp_group = lambda: dcp_group
    state.get_tp_group = lambda: tp_group
    for name in ("vllm", "vllm.distributed"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", state)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)
    return dcp_group, tp_group


def inputs_of(dtype):
    torch.manual_seed(0)
    return [torch.randn(M, H, D).to(dtype) for _ in range(W)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
def test_the_tp_groups_gather_lays_ranks_out_along_the_head_dim_as_the_dcpgroups_of(monkeypatch, dtype):
    xs = inputs_of(dtype)
    group, tp = groups_of(monkeypatch, xs)
    out = GATHER(group, xs[3], dim=1)
    ref = torch.cat(xs, dim=1)
    assert out.shape == (M, W * H, D) and out.dtype == dtype
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    # at most the first eager call of the process is compared with the DCP group's own gather
    GATHER(group, xs[3], dim=1)
    assert tp.gather.calls == 2 and group.device_communicator.calls <= 1


def test_what_it_does_not_take_goes_back_to_vllm(monkeypatch):
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    assert GATHER(group, xs[0], dim=0) is FallbackReason.OUT_OF_CONTRACT
    assert GATHER(group, xs[0][0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    other = types.SimpleNamespace(world_size=W, ranks=list(range(W)))
    assert GATHER(other, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    odd = torch.zeros(M, H, D - 1, dtype=torch.float8_e4m3fn)
    assert GATHER(group, odd, dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert GATHER(group, xs[0].to(torch.int32), dim=1) is FallbackReason.OUT_OF_CONTRACT
    # the TP group's own call of all_gather, which the hook wraps too
    assert GATHER(tp, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert tp.gather.calls == 0


@pytest.mark.parametrize("why", ["other ranks", "no aiter gather on the TP group"])
def test_a_tp_group_that_cannot_do_the_gather_faster_leaves_it_with_vllm(monkeypatch, why):
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    if why == "other ranks":
        tp.ranks = list(range(W, 2 * W))
    else:
        tp.device_communicator.use_aiter_tp_all_gather = False
    assert GATHER(group, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert tp.gather.calls == 0


def test_a_tp_gather_of_another_shape_goes_back_to_vllm(monkeypatch):
    """A gather that hands back its input's shape (an aiter that returns zeros in a capture's warm-up forward)."""
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    tp.all_gather = lambda input_, dim: torch.zeros_like(input_)
    assert GATHER(group, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert group.device_communicator.calls == 0


def test_a_capture_is_not_where_the_gathers_are_compared(monkeypatch):
    xs = inputs_of(torch.bfloat16)
    group, _ = groups_of(monkeypatch, xs, capturing=True)
    out = GATHER(group, xs[0], dim=1)
    assert torch.equal(out, torch.cat(xs, dim=1))
    assert group.device_communicator.calls == 0


# Kimi-K3.1's DSA decode on its image (models/kimi_k3: dcp_topk_merge, dsa_back, dsa_prologue, fp4_indexer_decode_prep,
# indexer_decode_meta). The routes that serve a decode step set a kernel's group up and warm every committed row
# count at their first served call of the process: here are the calls that go back to vLLM before that, and the
# indexer's metadata build, which keeps nothing.

K31 = "0.0.0+kk31.020490a.rocm100.rocm100"
AKR_DSA = "vllm.models.kimi_k3.amd.akr_dsa"
FP4_INDEXER = "vllm.models.kimi_k3.amd.dsa._fp4_indexer"
ROWS = torch.zeros(5, 8, dtype=torch.bfloat16)
DECODE_INDEXER = dict(q=ROWS, k=ROWS, weights=ROWS, cache=ROWS, out=ROWS, prefix=None, max_model_len=1024)


def k31_route(callee):
    (route,) = (d.route for d in hook.routes() if d.callee == callee and d.versions == (K31,))
    return route


@pytest.mark.parametrize(
    "op", ["dcp_topk_merge", "dsa_back", "dsa_prologue", "fp4_indexer_decode_prep", "indexer_decode_meta"]
)
def test_the_routes_of_kimi_k31s_dsa_ops_are_on_its_image_alone(op):
    """What these ops' routes replace is in vLLM's Kimi-K3.1-Pro image and in no release: hooked on that build, and
    on any other vLLM not at all (a route untested on the installed vLLM is not hooked)."""
    declared = [
        d for d in hook.routes() if d.route.__module__ == f"aklr.plugins.vllm.models.kimi_k3.{op}.api"
    ]
    assert declared and all(d.versions == (K31,) for d in declared)


class Builder:
    """vLLM's indexer metadata builder as the route first reads it, on the Kimi-K3.1 image's flattened decode path."""

    supports_varlen, use_flattening, compress_ratio, use_pcp, use_adaptive_verification = (
        False,
        True,
        1,
        False,
        False,
    )
    dcp_world_size, decode_threshold = 8, 5


def decode_step(**changes):
    step = dict(num_reqs=1, num_actual_tokens=5, dcp_local_seq_lens=torch.zeros(5), max_query_len=5)
    return types.SimpleNamespace(**step | changes)


@pytest.mark.parametrize(
    ("callee", "args", "kwargs", "reason"),
    [
        (f"{AKR_DSA}.gather_merge", (torch.zeros(5), ROWS, ROWS, 64, 64), {}, FallbackReason.NO_WORKLOAD),
        (f"{AKR_DSA}.sparse_mla_decode", (ROWS, ROWS, ROWS, ROWS, 1.0, torch.bfloat16), {}, None),
        (f"{AKR_DSA}.combine", (types.SimpleNamespace(), ROWS, ROWS, ROWS, None, None), {}, None),
        (f"{AKR_DSA}.prologue_a", (types.SimpleNamespace(), ROWS, ROWS, ROWS, ROWS, ROWS), {}, None),
        (f"{AKR_DSA}.prologue_b", (types.SimpleNamespace(), ROWS, 2048, ROWS), {}, None),
        (FP4_INDEXER, (), DECODE_INDEXER | dict(scores=ROWS, q_payload=ROWS), None),
        (FP4_INDEXER, (), DECODE_INDEXER | dict(scores=ROWS, fused_prep=True), None),
        (FP4_INDEXER, (), DECODE_INDEXER, None),
    ],
    ids=[
        "a_merge_of_no_rows_of_top_k",
        "a_sparse_mla_of_no_step_whose_merge_was_handed_over",
        "a_combine_of_no_step_whose_sparse_mla_was_handed_over",
        "a_prologue_of_a_layer_whose_fork_the_ops_did_not_answer",
        "an_index_query_of_a_layer_whose_prologue_the_op_did_not_run",
        "an_indexer_another_caller_prepared",
        "an_indexer_with_vllms_fused_key_insert",
        "an_indexer_without_dcp_score_rows",
    ],
)
def test_a_k31_dsa_call_the_routes_do_not_take_goes_back_to_vllm(callee, args, kwargs, reason):
    assert k31_route(callee)(*args, **kwargs) is (reason or FallbackReason.OUT_OF_CONTRACT)


def test_a_k31_dsa_layers_merge_is_launched_on_the_sparse_mlas_stream(monkeypatch):
    """A layer in its multi-stream decode: the merge's launch is kept for the sparse backend's call, which makes it
    on the main stream, behind its wait for ev_merge."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dsa_back, "amd_kernels_dsa", lambda layer: True)
    q, scores, slots, indptr = torch.zeros(40, 8), torch.zeros(40, 64), torch.zeros(40), torch.zeros(41)
    layer = types.SimpleNamespace(
        ms_state=types.SimpleNamespace(stage=1, q_lat=q, rows=40),
        indexer=types.SimpleNamespace(dcp_scores=scores),
        mla_attn=types.SimpleNamespace(impl=types.SimpleNamespace()),
    )
    # the layer's query gather is one kimi_k3_dsa_mid ran: the route notes the layer and makes no launch
    monkeypatch.setattr(dsa_mid, "query_gathered", lambda w, q_c: q)
    assert k31_route(f"{AKR_DSA}.qgather")(layer, None) is q
    launched = []
    assert dsa_back.merge_on_main(scores, slots, indptr, lambda: launched.append("merge")) is True
    assert launched == []
    # the sparse backend's call with that merge's slots: the kept launch first, then amd_kernels' own sparse MLA
    sparse_mla = k31_route(f"{AKR_DSA}.sparse_mla_decode")
    assert sparse_mla(q, ROWS, indptr, slots, 1.0, torch.bfloat16) is FallbackReason.OUT_OF_CONTRACT
    assert launched == ["merge"]
    # the next layer's query gather drops what this step noted
    assert k31_route(f"{AKR_DSA}.qgather")(types.SimpleNamespace(), None) is q
    assert dsa_back.merge_on_main(scores, slots, indptr, lambda: launched.append("merge")) is False


@pytest.mark.parametrize(
    ("builder", "step"),
    [
        ({"supports_varlen": True}, {}),
        ({"dcp_world_size": 1}, {}),
        ({}, {"dcp_local_seq_lens": None}),
        ({}, {"max_query_len": 6}),
        ({}, {"num_actual_tokens": 0}),
    ],
    ids=["a_varlen_builder", "no_dcp", "no_dcp_lengths", "a_prefill_among_the_rows", "no_token"],
)
def test_an_indexer_metadata_build_that_is_no_k31_decode_steps_goes_back_to_vllm(monkeypatch, builder, step):
    monkeypatch.setattr(
        indexer_meta, "kimi_k3_indexer_decode_meta", lambda *a, **k: pytest.fail("the op ran")
    )
    build = k31_route("vllm.v1.attention.backends.mla.indexer.DeepseekV32IndexerMetadataBuilder.build")
    for name, value in builder.items():
        monkeypatch.setattr(Builder, name, value)
    assert build(Builder(), 0, decode_step(**step)) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("reason", [None, FallbackReason.NOT_MEASURED], ids=["served", "the_op_declines"])
def test_a_k31_decode_steps_indexer_metadata_is_the_ops_into_vllms_buffers(monkeypatch, reason):
    """Served: the op gets the live request's rows of vLLM's tensors and the builder's buffers, and vLLM the metadata
    of those buffers. Declined: the op's reason, which sends the build back to vLLM."""
    indexer = types.ModuleType("vllm.v1.attention.backends.mla.indexer")
    indexer.DeepseekV32IndexerMetadata = indexer.DeepSeekV32IndexerDecodeMetadata = types.SimpleNamespace
    indexer.current_platform = types.SimpleNamespace(is_cuda=lambda: False)
    monkeypatch.setitem(sys.modules, indexer.__name__, indexer)
    calls = []
    monkeypatch.setattr(
        indexer_meta, "kimi_k3_indexer_decode_meta", lambda *a, **k: calls.append((a, k)) or reason
    )
    builder = Builder()
    builder.decode_seq_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.expanded_block_table_buffer = torch.zeros(16, 4, dtype=torch.int32)
    builder.per_req_decode_lens_buffer = builder.decode_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.global_decode_seq_lens_buffer = torch.zeros(16, dtype=torch.int32)
    builder.dcp_rank, builder.cp_kv_cache_interleave_size, builder.scheduler_metadata_buffer = 0, 1, None
    offsets = torch.tensor([0, 5], dtype=torch.int32)
    step = decode_step(
        query_start_loc_cpu=offsets,
        query_start_loc=offsets.clone(),
        block_table_tensor=torch.zeros(1, 4, dtype=torch.int32),
        seq_lens=torch.full((1,), 100, dtype=torch.int32),
        max_seq_len=100,
        slot_mapping=None,
    )
    build = k31_route("vllm.v1.attention.backends.mla.indexer.DeepseekV32IndexerMetadataBuilder.build")
    built = build(builder, 0, step)
    ((args, kwargs),) = calls
    assert args[0] is step.block_table_tensor and args[1] is step.seq_lens and args[2].shape == (5, 4)
    assert args[2].data_ptr() == builder.expanded_block_table_buffer.data_ptr()
    assert kwargs["staged_seq_lens"] is builder.decode_seq_lens_buffer and kwargs[
        "staged_decode_lens"
    ].shape == (5,)
    assert (kwargs["window"], kwargs["dcp_size"], kwargs["dcp_rank"], kwargs["cp_interleave"]) == (5, 8, 0, 1)
    if reason is not None:
        assert built is reason
        return
    assert (built.num_decodes, built.num_decode_tokens, built.num_prefills) == (1, 5, 0)
    assert built.decode.block_table is args[2] and built.decode.decode_is_uniform


def top_k_row(scores, magnitudes, topk=64):
    """The indexer reference's expected outputs of one row of ``len(scores)`` keys, these its keys' reference scores
    and magnitudes: its ``topk`` highest keys by descending score."""
    by_key = torch.tensor([scores], dtype=torch.float32)
    ranked = by_key.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    return dict(
        indices=ranked.to(torch.int32),
        scores=by_key.gather(-1, ranked),
        cache=torch.zeros(4, dtype=torch.uint8),
        scores_by_key=by_key,
        scores_magnitude=torch.tensor([magnitudes], dtype=torch.float32),
        row_keys=torch.tensor([len(scores)]),
    )


@pytest.mark.parametrize(
    ("last_two", "first_magnitude", "reported_score", "failing"),
    [
        ((1.0, 1.0 - 2**-17), 1.0, None, []),
        ((200.0, 63.0), 2.0**23, None, ["indices", "scores"]),
        ((1.0, 0.99998), 1.0, 1.0, ["scores"]),
    ],
    ids=[
        "a_key_within_both_keys_tolerances_of_the_topkth_takes_its_place",
        "a_key_far_below_the_topkth_does_not_beside_a_key_of_large_magnitude",
        "a_score_off_its_own_keys_fails_where_it_equals_the_one_it_displaced",
    ],
)
def test_the_k31_indexers_check_holds_a_taken_key_and_its_score_to_their_own_tolerances(
    last_two, first_magnitude, reported_score, failing
):
    """A row of 65 keys, top 64: keys 0 to 62 far ahead, key 63 the reference's 64th, key 64 the kernel's in its
    place with its own score (or ``reported_score``); key 0's magnitude widens only its own tolerance."""
    expected = top_k_row([1000.0 + i for i in range(63)] + list(last_two), [first_magnitude] + [1.0] * 64)
    ids = torch.tensor([list(range(63)) + [64]], dtype=torch.int32)
    scores = expected["scores_by_key"].gather(-1, ids.long())
    if reported_score is not None:
        scores[0, -1] = reported_score
    outputs = dict(indices=ids, scores=scores, cache=expected["cache"].clone())
    schema = OpCase.of(KIMI_K3_FP4_INDEXER_DECODE.contract_id).schema()
    assert sorted(KIMI_K3_FP4_INDEXER_DECODE.reference.check(outputs, expected, schema)) == failing
