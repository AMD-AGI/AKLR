# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's pooled rows gathered as MXFP4 on vLLM (CPU): the pooling's route in a token-sharded step, which
the ranks take together or not at all, with the experts' route handing the gathered rows to the owned experts as
their ``a1`` and ``a1_scale``."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
POOL = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkMoE._pool"]
DEFER_NORM = DECLARED["vllm.models.muse_spark.amd.model.fused_rmsnorm_expand"]
EXPERTS_APPLY = DECLARED["vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterRouteExperts.apply"]
BF16 = torch.bfloat16
# a step of 4 rows over a group of 2 ranks, 2 rows a rank; rows of 64 values, 34 bytes packed
TP, STEP_ROWS, RANK_ROWS, POOLED, TOPK = 2, 4, 2, 64, 2
PACKED = POOLED // 2 + POOLED // 32
# the experts' routes remember a layer by its norm weight's id: every weight made here stays alive, so that no id
# comes back
WEIGHTS = []


class Op:
    """An op as the routes see it: the dispatcher's verdict (``reason``: None when it serves), then the call, which
    returns ``out`` (the row quantization's packed rows; the owned experts' route slots)."""

    def __init__(self, reason=None, out=None):
        self.reason, self.out, self.calls = reason, out, []

    def fallback_reason(self, *args, **kwargs):
        return self.reason

    def serving(self, *args, **kwargs):
        return self.reason if self.reason is not None else SimpleNamespace(misc={"module_name": "pkg.kernel"})

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return self.out if self.out is not None else torch.empty(0, dtype=torch.int32)


class TokenShard:
    """vLLM's token shard of a step as the route reads it: the step's rows, and the all-gather of a rank's rows,
    here every rank holding this rank's (``gathered`` keeps what was handed in)."""

    def __init__(self):
        self.num_tokens, self.gathered = STEP_ROWS, []

    def gather(self, x):
        self.gathered.append(x)
        return torch.cat([x] * TP)[: self.num_tokens]


class UlyssesShard(TokenShard):
    """vLLM's own step that gathers its rows as MXFP4."""


class MuseSparkMoE:
    """vLLM 0.35.0's MoE layer as its pooling reads it, the pooler keeping a row's first POOLED values."""

    def __init__(self):
        self.pre_expert_norm = SimpleNamespace(
            weight=torch.ones(POOLED, dtype=BF16),
            has_weight=True,
            applies_weight_before_norm=False,
            variance_epsilon=1e-6,
            fused_gain_center=1.0,
        )
        WEIGHTS.append(self.pre_expert_norm.weight)
        self._experts_take_expanded_input = True
        self.top_k = TOPK
        self.pooled = []

    def pooler(self, hidden_states):
        self.pooled.append(hidden_states)
        return hidden_states[:, :POOLED].contiguous(), None


class Experts(SimpleNamespace):
    """vLLM's MuseSparkAiterRouteExperts of an expert-parallel MoE without tensor parallelism, as the experts' route
    reads it; ``parked``: the route buffer it was handed to return, ``parked_mask``: the mask beside it."""

    def _park_route_output(self, output, expert_map=None):
        self.parked, self.parked_mask = output, expert_map


def experts_of():
    return Experts(
        moe_config=SimpleNamespace(
            hidden_dim_unpadded=POOLED,
            intermediate_size_per_partition=8,
            intermediate_size_per_partition_unpadded=8,
            intermediate_pad=None,
            moe_parallel_config=SimpleNamespace(tp_size=1),
        ),
        quant_config=SimpleNamespace(
            use_mxfp4_w4a4=True, w1_bias=None, w2_bias=None, w1_scale=object(), w2_scale=object()
        ),
    )


@pytest.fixture
def step(monkeypatch):
    """A layer's token-sharded step on rank 0 of two: the row quantization's op and the owned experts' both
    serving, their committed schemas at this step's sizes (2 rows a rank, 4 a step) and the MoE tail's elsewhere;
    the group without a CPU group (this rank alone decides); no graph being captured; vLLM's own experts in
    ``vllm``."""
    packed = torch.arange(RANK_ROWS * PACKED, dtype=torch.uint8).view(RANK_ROWS, PACKED)
    state = SimpleNamespace(
        layer=MuseSparkMoE(),
        shard=TokenShard(),
        experts=experts_of(),
        rows=torch.zeros(RANK_ROWS, 2 * POOLED, dtype=BF16),
        packed=packed,
        quant=Op(out=packed),
        owned=Op(),
        zeroing=Op(FallbackReason.DISABLED),
        mask=torch.tensor([1, 0, 1, 0, 0], dtype=torch.int32),
        topk_ids=torch.zeros(STEP_ROWS, TOPK, dtype=torch.int32),
        output=torch.empty(STEP_ROWS, TOPK, POOLED, dtype=BF16),
        vllm=[],
    )
    monkeypatch.setattr(api, "muse_spark_row_quant", state.quant)
    monkeypatch.setattr(api, "muse_spark_moe_owned", state.owned)
    monkeypatch.setattr(api, "muse_spark_moe", state.zeroing)
    monkeypatch.setattr(api.row_quant, "committed_rows", lambda: frozenset({RANK_ROWS}))
    monkeypatch.setattr(api.moe_owned, "committed_rows", lambda: frozenset({STEP_ROWS}))
    monkeypatch.setattr(api.moe_owned, "committed_mxfp4_rows", lambda: frozenset({STEP_ROWS}))
    monkeypatch.setattr(api.moe_tail, "committed_rows", lambda: frozenset({8, 16}))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(cpu_group=None, world_size=TP, rank_in_group=0)
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    originals = {
        DEFER_NORM: lambda x, *_: state.vllm.append("norm") or x,
        EXPERTS_APPLY: lambda experts, output, hidden_states, *_: state.vllm.append(
            ("experts", hidden_states)
        ),
    }
    monkeypatch.setattr(api, "original", originals.get)
    return state


def run_experts(state, hidden_states):
    """FusedMoEKernelModularImpl._fused_experts' call of the experts' apply on the step's rows."""
    return EXPERTS_APPLY(
        state.experts,
        state.output,
        hidden_states,
        object(),
        object(),
        torch.ones_like(state.topk_ids, dtype=torch.float32),
        state.topk_ids,
        SimpleNamespace(name="SILU"),
        4,
        state.mask,
        None,
        None,
        object(),
        object(),
        None,
        False,
    )


def vllms_step(state):
    """A step whose pooling the route left to vLLM: it gathers the pooled rows themselves, and its norm's route
    and its experts' take them."""
    assert POOL(state.layer, state.rows, state.shard) is FallbackReason.OUT_OF_CONTRACT
    gathered = torch.zeros(STEP_ROWS, POOLED, dtype=BF16)
    norm = state.layer.pre_expert_norm
    if DEFER_NORM(gathered, norm.weight, 1e-6, 1.0, False, TOPK) is gathered:
        run_experts(state, gathered)


def test_a_sizes_first_step_is_vllms_and_the_next_gathers_the_rows_as_mxfp4(step):
    """The first step of a size tells whether the owned experts serve it; from the second on the rank quantizes
    its own pooled rows, gathers the packed rows once, and the experts take the gathered rows' two parts."""
    vllms_step(step)
    assert step.quant.calls == [] and step.shard.gathered == [] and len(step.owned.calls) == 1
    for served in (1, 2):
        placeholder = POOL(step.layer, step.rows, step.shard)
        assert placeholder.shape == (STEP_ROWS, POOLED) and placeholder.dtype == BF16
        ((pooled, weight), kwargs) = step.quant.calls[-1]
        assert len(step.quant.calls) == served and pooled.shape == (RANK_ROWS, POOLED)
        assert weight is step.layer.pre_expert_norm.weight and kwargs == {"eps": 1e-6, "gain_center": 1.0}
        # one gather, of the packed rows as bf16 words
        assert len(step.shard.gathered) == served
        assert step.shard.gathered[-1].dtype == BF16 and step.shard.gathered[-1].shape == (
            RANK_ROWS,
            PACKED // 2,
        )
        assert run_experts(step, placeholder) is None
        args, kwargs = step.owned.calls[-1]
        assert args[0] is placeholder and args[1] is weight and args[2] is step.topk_ids
        assert kwargs["rows"] == "mxfp4" and (kwargs["eps"], kwargs["gain_center"]) == (1e-6, 1.0)
        a1, a1_scale = kwargs["a1"], kwargs["a1_scale"]
        # row-major, each on its own: what the op's dispatcher takes
        assert a1.is_contiguous() and a1_scale.is_contiguous()
        assert (a1.dtype, a1_scale.dtype) == (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu)
        everyones = torch.cat([step.packed] * TP)
        assert torch.equal(a1.view(torch.uint8), everyones[:, : POOLED // 2])
        assert torch.equal(a1_scale.view(torch.uint8), everyones[:, POOLED // 2 :])
        assert step.experts.parked.data_ptr() == step.output.data_ptr() and api.owned_routes(
            step.experts.parked
        )
        assert step.experts.parked_mask is step.mask
    assert step.zeroing.calls == [] and step.vllm == []


@pytest.mark.parametrize(
    "case",
    [
        "a_ulysses_step",
        "no_norm",
        "an_input_scale",
        "fp32_rows",
        "a_capture",
        "other_rows",
        "other_step_rows",
    ],
)
def test_what_is_not_the_step_the_ops_serve_keeps_vllms_pooling(step, monkeypatch, case):
    """vLLM's own MXFP4 gather, a layer without the norm the op computes, a graph capture, and sizes without a
    committed schema: nothing is asked of the ranks, and the pooler is not run."""
    if case == "a_ulysses_step":
        step.shard = UlyssesShard()
    elif case == "no_norm":
        step.layer.pre_expert_norm = None
    elif case == "an_input_scale":
        step.layer.pre_expert_norm.applies_weight_before_norm = True
    elif case == "fp32_rows":
        step.rows = step.rows.float()
    elif case == "a_capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif case == "other_rows":
        monkeypatch.setattr(api.row_quant, "committed_rows", lambda: frozenset({RANK_ROWS + 1}))
    else:
        monkeypatch.setattr(api.moe_owned, "committed_mxfp4_rows", lambda: frozenset({STEP_ROWS + 1}))
    for _ in range(3):
        assert POOL(step.layer, step.rows, step.shard) is FallbackReason.OUT_OF_CONTRACT
    assert step.quant.calls == [] and step.shard.gathered == [] and step.layer.pooled == []


@pytest.mark.parametrize("who", ["this_rank", "another_rank"])
def test_where_the_owned_experts_do_not_serve_a_rank_every_rank_keeps_vllms_gather(step, monkeypatch, who):
    """The ranks agree at the size's second step on what each saw at the first: one rank whose owned experts
    declined keeps every rank's gather vLLM's, for this step and the later ones, which ask nobody again."""
    asked = []
    if who == "this_rank":
        step.owned.reason = FallbackReason.NOT_MEASURED
    else:
        monkeypatch.setattr(api.ranks, "all_ranks", lambda ok, cpu_group: asked.append(ok) and False)
    for _ in range(3):
        vllms_step(step)
    assert step.quant.calls == [] and step.shard.gathered == []
    assert asked == ([] if who == "this_rank" else [True])


@pytest.mark.parametrize(
    ("reason", "is_asked_again"),
    [(FallbackReason.DISABLED, False), (FallbackReason.NOT_WARMED, True)],
    ids=["disabled", "not_warmed"],
)
def test_a_row_quantization_the_ranks_dispatchers_decline_keeps_vllms_gather(step, reason, is_asked_again):
    """The ranks agree on the row quantization's dispatcher too: declined, every step of the size is vLLM's; a
    verdict of the moment (a Point not warmed yet) is asked again at the next step."""
    step.quant.reason = reason
    vllms_step(step)
    vllms_step(step)
    assert step.quant.calls == [] and step.shard.gathered == []
    step.quant.reason = None
    if is_asked_again:
        assert POOL(step.layer, step.rows, step.shard).shape == (STEP_ROWS, POOLED)
        assert len(step.quant.calls) == 1
    else:
        vllms_step(step)
        assert step.quant.calls == []


def test_a_rank_that_declines_a_step_the_ranks_agreed_on_raises(step):
    """Its peers are gathering packed rows: gathering the pooled rows here would mix the two in one all-gather."""
    vllms_step(step)
    run_experts(step, POOL(step.layer, step.rows, step.shard))
    step.quant.reason = FallbackReason.DISABLED
    with pytest.raises(RuntimeError, match="muse_spark_row_quant@1.0"):
        POOL(step.layer, step.rows, step.shard)


def test_each_layer_is_agreed_on_its_own(step):
    """What the ranks agreed for a layer's step of a size says nothing of another layer: each starts with a step of
    vLLM's."""
    vllms_step(step)
    run_experts(step, POOL(step.layer, step.rows, step.shard))
    first = step.layer
    step.layer = MuseSparkMoE()
    vllms_step(step)
    assert len(step.quant.calls) == 1
    run_experts(step, POOL(step.layer, step.rows, step.shard))
    assert len(step.quant.calls) == 2
    step.layer = first
    run_experts(step, POOL(step.layer, step.rows, step.shard))
    assert len(step.quant.calls) == 3


def test_mxfp4_rows_the_owned_experts_decline_reach_vllms_experts_as_its_own_pre_quantized_rows(step, caplog):
    """The experts' op declining rows that arrived as MXFP4 (on this rank alone: nothing in it waits on a peer),
    vLLM's experts take them as the rows and scales its Ulysses step attaches, each tensor on its own; the other
    experts' op, which would read the placeholder's values, is not asked, and no norm is run. That was the size's
    trial step: the ranks agree at the next on what each saw, and the size's steps are vLLM's gather again."""
    vllms_step(step)
    step.vllm.clear()
    step.owned.reason = FallbackReason.NOT_MEASURED
    placeholder = POOL(step.layer, step.rows, step.shard)
    assert run_experts(step, placeholder) is None
    ((what, handed),) = step.vllm
    assert what == "experts" and handed is placeholder
    a1, a1_scale = vars(handed)["_muse_ulysses_prequant"]
    assert a1.is_contiguous() and a1_scale.is_contiguous()
    assert (a1.dtype, a1_scale.dtype) == (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu)
    everyones = torch.cat([step.packed] * TP)
    assert torch.equal(a1.view(torch.uint8), everyones[:, : POOLED // 2])
    assert torch.equal(a1_scale.view(torch.uint8), everyones[:, POOLED // 2 :])
    assert step.zeroing.calls == []
    step.owned.reason = None
    gathered = len(step.shard.gathered)
    for _ in range(3):
        vllms_step(step)
    assert len(step.quant.calls) == 1 and len(step.shard.gathered) == gathered
    assert caplog.text.count("did not take a token-sharded step's MXFP4 rows") == 1


def test_mxfp4_rows_at_an_experts_call_the_ops_do_not_take_reach_vllms_experts_as_pre_quantized_rows(step):
    """Rows that arrived as MXFP4 at a call of the experts neither op takes (here experts padded to another
    intermediate size): the owned experts' op is not asked, and vLLM's experts take the rows as its Ulysses
    step's."""
    vllms_step(step)
    step.vllm.clear()
    placeholder = POOL(step.layer, step.rows, step.shard)
    step.experts.moe_config.intermediate_pad = 8
    assert run_experts(step, placeholder) is None
    ((what, handed),) = step.vllm
    assert what == "experts" and handed is placeholder
    a1, a1_scale = vars(handed)["_muse_ulysses_prequant"]
    everyones = torch.cat([step.packed] * TP)
    assert torch.equal(a1.view(torch.uint8), everyones[:, : POOLED // 2])
    assert torch.equal(a1_scale.view(torch.uint8), everyones[:, POOLED // 2 :])
    # the one call of the size's first step, on the pooled rows
    assert len(step.owned.calls) == 1 and step.zeroing.calls == []


def test_where_another_ranks_owned_experts_did_not_take_the_mxfp4_rows_every_rank_keeps_vllms_gather(
    step, monkeypatch
):
    """This rank's experts' op took the trial step's rows; the ranks' agreement at the next step says one rank's
    did not: no rank gathers the size as MXFP4 again."""
    vllms_step(step)
    assert run_experts(step, POOL(step.layer, step.rows, step.shard)) is None
    asked = []
    monkeypatch.setattr(api.ranks, "all_ranks", lambda ok, cpu_group: asked.append(ok) and False)
    for _ in range(3):
        vllms_step(step)
    assert asked == [True] and len(step.quant.calls) == 1
