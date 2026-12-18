# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's paired routes on vLLM: the pooled rows' norm left to the experts (fused_rmsnorm_expand's route), and
the experts' route that runs the norm and the experts as one op, or vLLM's own norm and then its experts where the op
declines."""

import gc
import json
import types
import weakref
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api
from aklr.plugins.vllm.models.muse_spark.moe_owned.contract import MUSE_SPARK_MOE_OWNED

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
DEFER_NORM = DECLARED["vllm.models.muse_spark.amd.model.fused_rmsnorm_expand"]
EXPERTS_APPLY = DECLARED["vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.apply"]
FINALIZE_IMPL = DECLARED[
    "vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.finalize_weight_and_reduce_impl"
]
# the routes remember a layer by its norm weight's id: every weight made here stays alive, so that no id comes back
WEIGHTS = []


def layer_weight():
    WEIGHTS.append(torch.ones(4, dtype=torch.bfloat16))
    return WEIGHTS[-1]


class Experts(SimpleNamespace):
    """vLLM's MuseSparkAiterExperts as the route reads it; ``parked``: the op's output it was handed to return, and
    ``parked_mask``: the expert mask parked beside it."""

    def _park_route_output(self, output, expert_map=None):
        self.parked, self.parked_mask = output, expert_map


class Op:
    """The op as the routes see it: dispatch's question (``reason``: None when it serves), then the call."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def fallback_reason(self, *args, **kwargs):
        return self.reason

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        # the owned-routes op returns its route slots
        return kwargs.get("out", torch.empty(0, dtype=torch.int32))


class ParallelExperts(Experts):
    """MuseSparkAiterExperts under expert parallelism: its parked output may come with the expert map vLLM's finalize
    takes (``_RouteOutputHandoff``)."""

    _route_output = _route_expert_map = None

    def _park_route_output(self, output, expert_map=None):
        self.parked = self._route_output = output
        self.parked_mask = self._route_expert_map = expert_map

    def _take_route_expert_map(self):
        expert_map, self._route_expert_map = self._route_expert_map, None
        return expert_map


def parallel_experts_of(tp_size=1):
    """MXFP4 experts of an expert-parallel MoE; ``tp_size`` is its MoE tensor parallelism."""
    experts = ParallelExperts(**vars(experts_of()))
    experts.moe_config.moe_parallel_config = SimpleNamespace(tp_size=tp_size)
    return experts


def experts_of():
    """MXFP4 experts the op computes."""
    return Experts(
        moe_config=SimpleNamespace(
            hidden_dim_unpadded=4,
            intermediate_size_per_partition=8,
            intermediate_size_per_partition_unpadded=8,
            intermediate_pad=None,
        ),
        quant_config=SimpleNamespace(
            use_mxfp4_w4a4=True, w1_bias=None, w2_bias=None, w1_scale=object(), w2_scale=object()
        ),
    )


def pool(hidden_states, weight, topk=2):
    """MuseSparkMoE._pool's call of fused_rmsnorm_expand."""
    return DEFER_NORM(hidden_states, weight, 1e-6, 1.0, False, topk)


def run_experts(experts, output, hidden_states, topk_ids, expert_map=None):
    """FusedMoEKernelModularImpl._fused_experts' call of the experts' apply."""
    return EXPERTS_APPLY(
        experts,
        output,
        hidden_states,
        object(),
        object(),
        torch.ones_like(topk_ids, dtype=torch.float32),
        topk_ids,
        SimpleNamespace(name="SILU"),
        2,
        torch.arange(2) if expert_map is None else expert_map,
        None,
        None,
        object(),
        object(),
        None,
        False,
    )


def test_rows_without_a_deferred_norm_run_vllm():
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    assert run_experts(experts_of(), None, torch.zeros(2, 4), topk_ids) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("hidden_states", "weight", "input_scale"),
    [
        (torch.zeros(2, 4, dtype=torch.bfloat16), None, False),
        (torch.zeros(2, 4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.bfloat16), True),
        (torch.zeros(2, 4), torch.ones(4, dtype=torch.bfloat16), False),
        (torch.zeros(0, 4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.bfloat16), False),
    ],
    ids=["no_weight", "input_scale", "fp32_rows", "no_rows"],
)
def test_a_norm_the_op_does_not_compute_stays_with_vllm(hidden_states, weight, input_scale):
    assert DEFER_NORM(hidden_states, weight, 1e-6, 1.0, input_scale, 2) is FallbackReason.OUT_OF_CONTRACT


def test_the_pooled_rows_reach_the_op_with_their_norm(monkeypatch):
    """The norm is left to the experts: the pooled rows come back as they are, and the op takes them with the norm's
    weight, epsilon and gain, writing vLLM's output, which is parked with the experts' mask for the finalize."""
    op = Op()
    monkeypatch.setattr(api, "muse_spark_moe", op)
    weight, experts = layer_weight(), experts_of()
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    assert pool(hidden_states, weight) is hidden_states and op.calls == []
    expert_mask = torch.tensor([1, 0, 0], dtype=torch.int32)
    assert run_experts(experts, output, hidden_states, topk_ids, expert_mask) is None
    assert experts.parked.data_ptr() == output.data_ptr()  # vLLM returns the parked output
    assert experts.parked_mask is expert_mask
    ((args, kwargs),) = op.calls
    assert args[0] is hidden_states and args[1] is weight and args[2] is topk_ids
    assert args[5] is experts.quant_config.w1_scale and args[7] is experts.quant_config.w2_scale
    assert kwargs == {"eps": 1e-6, "gain_center": 1.0, "out": output}
    # the norm is taken: the same rows without one are vLLM's again
    assert run_experts(experts, output, hidden_states, topk_ids) is FallbackReason.OUT_OF_CONTRACT


def test_at_a_row_count_of_the_moe_tails_the_routes_are_parked_without_a_mask(monkeypatch):
    """muse_spark_moe writes every route, zeros for the other ranks' experts. At a row count the MoE tail's op has
    (a decode step's) the routes are parked alone, as vLLM's own experts park theirs: the tail reads them all, and
    with a mask beside them it would be vLLM's finalize."""
    monkeypatch.setattr(api, "muse_spark_moe", Op())
    monkeypatch.setattr(api.moe_tail, "committed_rows", lambda: frozenset({2}))
    weight, experts = layer_weight(), experts_of()
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    pool(hidden_states, weight)
    expert_mask = torch.tensor([1, 0, 0], dtype=torch.int32)
    assert (
        run_experts(experts, output, hidden_states, torch.zeros(2, 2, dtype=torch.int32), expert_mask) is None
    )
    assert experts.parked.data_ptr() == output.data_ptr() and experts.parked_mask is None


def test_a_deferred_norm_lost_on_the_way_ends_the_step(monkeypatch):
    """Rows other than the pooled ones reach the experts while a norm is left to them: vLLM's
    apply would run on unnormalized rows."""
    monkeypatch.setattr(api, "muse_spark_moe", Op())
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    pool(hidden_states, layer_weight())
    try:
        with pytest.raises(RuntimeError, match="other than the pooled"):
            run_experts(experts_of(), output, torch.zeros(2, 4), topk_ids)
    finally:
        run_experts(experts_of(), output, hidden_states, topk_ids)  # takes the norm left


@pytest.mark.parametrize(
    ("reason", "is_remembered"),
    [(FallbackReason.NOT_MEASURED, True), (FallbackReason.NOT_WARMED, False)],
    ids=["not_measured", "not_warmed"],
)
def test_a_declined_op_runs_vllms_norm_then_its_experts(monkeypatch, reason, is_remembered):
    """A declined fused op normalizes once with the function the norm's route replaced, then hands those rows to the
    experts' apply it replaced; a refusal that does not depend on the moment keeps the layer's next rows with vLLM."""
    calls = []
    weight, experts, op = layer_weight(), experts_of(), Op(reason)
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    normalized = torch.full_like(output, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    result = object()

    def vllms_norm(x, norm_weight, eps, gain_center, input_scale, repeats):
        calls.append("norm")
        assert x is hidden_states and norm_weight is weight
        assert (eps, gain_center, input_scale, repeats) == (1e-6, 1.0, False, 2)
        return normalized

    def vllms_experts(self, output, hidden_states, *rest):
        calls.append("experts")
        assert self is experts and hidden_states is normalized
        return result

    monkeypatch.setattr(api, "muse_spark_moe", op)
    # the functions the routes replaced, as the hook hands them back
    monkeypatch.setattr(api, "original", {DEFER_NORM: vllms_norm, EXPERTS_APPLY: vllms_experts}.get)
    assert pool(hidden_states, weight) is hidden_states and calls == []
    assert run_experts(experts, output, hidden_states, topk_ids) is result
    ((args, kwargs),) = op.calls
    assert args[0] is hidden_states and kwargs["out"] is output
    assert calls == ["norm", "experts"]
    again = pool(hidden_states, weight)
    if is_remembered:
        assert again is FallbackReason.OUT_OF_CONTRACT
    else:
        assert again is hidden_states
        run_experts(experts, output, hidden_states, topk_ids)  # takes the norm left


@pytest.fixture
def owned_rows(monkeypatch):
    """The owned-routes op's committed schemas serve steps of 2 rows; the MoE tail's, 8 and 16."""
    monkeypatch.setattr(api.moe_owned, "committed_rows", lambda: frozenset({2, 8}))
    monkeypatch.setattr(api.moe_tail, "committed_rows", lambda: frozenset({8, 16}))


def owned_step(rows=2):
    """A step of an expert-parallel MoE without tensor parallelism: its experts, rows, vLLM's route buffer, routes
    and the experts' mask (experts 0 and 2 of four, then the always-masked slot)."""
    return SimpleNamespace(
        weight=layer_weight(),
        experts=parallel_experts_of(),
        hidden_states=torch.zeros(rows, 4, dtype=torch.bfloat16),
        output=torch.empty(rows, 2, 4, dtype=torch.bfloat16),
        topk_ids=torch.zeros(rows, 2, dtype=torch.int32),
        mask=torch.tensor([1, 0, 1, 0, 0], dtype=torch.int32),
    )


def run_step(step):
    """The step's pooled rows through the norm's route, then the experts' route: what each returned."""
    pooled = pool(step.hidden_states, step.weight)
    if pooled is not step.hidden_states:
        return pooled, None
    return pooled, run_experts(step.experts, step.output, step.hidden_states, step.topk_ids, step.mask)


def test_owned_routes_reach_vllms_finalize_with_the_expert_map(monkeypatch, owned_rows):
    """Where the owned-routes op serves, it writes vLLM's buffer itself and leaves the other ranks' routes: the experts
    park the buffer with aiter's mask, and the reducer vLLM builds next carries the expert map made from it."""
    owned, zeroing, impl = Op(), Op(), SimpleNamespace(take_route_expert_map=None)
    monkeypatch.setattr(api, "muse_spark_moe_owned", owned)
    monkeypatch.setattr(api, "muse_spark_moe", zeroing)
    monkeypatch.setattr(api, "original", {FINALIZE_IMPL: lambda experts: impl}.get)
    step = owned_step()
    assert run_step(step) == (step.hidden_states, None)
    assert zeroing.calls == []
    ((args, kwargs),) = owned.calls
    assert args[:4] == (step.hidden_states, step.weight, step.topk_ids, step.mask)
    assert args[8].data_ptr() == step.output.data_ptr() and args[8].shape == (2, 2, 4)
    assert kwargs == {"eps": 1e-6, "gain_center": 1.0}
    assert step.experts.parked.data_ptr() == step.output.data_ptr()
    assert api.owned_routes(step.experts.parked) and step.experts.parked_mask is step.mask
    assert FINALIZE_IMPL(step.experts) is impl
    assert impl.take_route_expert_map().tolist() == [0, -1, 1, -1, -1]
    # taken: the next finalize, of rows the op did not write, is vLLM's own
    assert FINALIZE_IMPL(step.experts) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("is_inference", [False, True], ids=["a_plain_mask", "an_inference_tensor"])
def test_the_expert_map_follows_a_mask_written_since(monkeypatch, owned_rows, is_inference):
    """The map is made again when the mask was written in place; a mask that is an inference tensor, which has no
    version counter to tell a write by, is read at every finalize."""
    monkeypatch.setattr(api, "muse_spark_moe_owned", Op())
    monkeypatch.setattr(api, "muse_spark_moe", Op())
    monkeypatch.setattr(api, "original", {FINALIZE_IMPL: lambda experts: SimpleNamespace()}.get)
    step, maps = owned_step(), []
    with torch.inference_mode(is_inference):
        step.mask = torch.zeros(5, dtype=torch.int32)
        for owned in ([0, 2], [1, 2]):
            step.mask.zero_()
            step.mask[owned] = 1
            run_step(step)
            for _ in range(2):  # the second finalize of the same mask gets the same map
                step.experts.parked = None
                run_step(step)
                maps.append(FINALIZE_IMPL(step.experts).take_route_expert_map().tolist())
    assert maps == [[0, -1, 1, -1, -1]] * 2 + [[-1, 0, 1, -1, -1]] * 2


def test_the_expert_map_lives_with_its_experts(monkeypatch, owned_rows):
    """Nothing but the experts object holds the map made from its mask: a model that goes takes it with it."""
    monkeypatch.setattr(api, "muse_spark_moe_owned", Op())
    monkeypatch.setattr(api, "muse_spark_moe", Op())
    monkeypatch.setattr(api, "original", {FINALIZE_IMPL: lambda experts: SimpleNamespace()}.get)
    step = owned_step()
    run_step(step)
    expert_map = FINALIZE_IMPL(step.experts).take_route_expert_map()
    made = weakref.ref(expert_map)
    del step, expert_map
    gc.collect()
    assert made() is None


@pytest.mark.parametrize(
    ("tp_size", "rows", "owned_reason"),
    [(8, 2, None), (1, 4, None), (1, 8, None), (1, 2, FallbackReason.NOT_MEASURED)],
    ids=["tensor_parallel_moe", "rows_without_a_schema", "rows_of_the_moe_tail", "owned_op_declines"],
)
def test_routes_left_to_the_zeroing_op_keep_vllms_finalize(
    monkeypatch, owned_rows, tp_size, rows, owned_reason
):
    """The owned-routes op is not asked for a tensor-parallel MoE (its routes are all-reduced before the norm), at
    a row count without a schema of its own, nor at one of the MoE tail's, whose ranks decide a step together; where
    it is asked and declines, muse_spark_moe writes every route. Either way vLLM's finalize reads every route."""
    owned, zeroing = Op(owned_reason), Op()
    monkeypatch.setattr(api, "muse_spark_moe_owned", owned)
    monkeypatch.setattr(api, "muse_spark_moe", zeroing)
    step = owned_step(rows)
    step.experts.moe_config.moe_parallel_config.tp_size = tp_size
    assert run_step(step) == (step.hidden_states, None)
    assert len(owned.calls) == (owned_reason is not None)
    ((args, kwargs),) = zeroing.calls
    assert kwargs["out"] is step.output and step.experts.parked.data_ptr() == step.output.data_ptr()
    assert not api.owned_routes(step.experts.parked)
    assert FINALIZE_IMPL(step.experts) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    "known_layer", [False, True], ids=["a_layers_first_step", "a_layer_seen_at_other_rows"]
)
def test_the_owned_op_serves_where_muse_spark_moe_does_not(monkeypatch, owned_rows, known_layer):
    """With muse_spark_moe out (disabled, or without the Point), the norm is still left to the experts at the
    owned-routes op's rows, whose verdict needs vLLM's route buffer: the op serves every such step, the layer's
    first and the later ones, also when the layer was seen at another row count before."""
    owned, zeroing = Op(), Op(FallbackReason.DISABLED)
    monkeypatch.setattr(api, "muse_spark_moe_owned", owned)
    monkeypatch.setattr(api, "muse_spark_moe", zeroing)
    monkeypatch.setattr(api, "original", {DEFER_NORM: lambda x, *_: x, EXPERTS_APPLY: lambda *_: None}.get)
    step = owned_step()
    if known_layer:
        other = owned_step(4)
        other.weight, other.experts = step.weight, step.experts
        run_step(other)  # falls back: vLLM's norm, then its experts
        assert run_step(other) == (FallbackReason.OUT_OF_CONTRACT, None)
        assert owned.calls == []
    for served in (1, 2, 3):
        assert run_step(step) == (step.hidden_states, None)
        assert len(owned.calls) == served and api.owned_routes(step.experts.parked)
    # asked at the other row count only
    assert len(zeroing.calls) == known_layer


@pytest.mark.parametrize(
    ("owned_reason", "is_remembered"),
    [(FallbackReason.DISABLED, True), (FallbackReason.NOT_WARMED, False)],
    ids=["disabled", "not_warmed"],
)
def test_a_step_neither_op_serves_goes_back_to_vllm(monkeypatch, owned_rows, owned_reason, is_remembered):
    """Both ops declining, the step runs vLLM's norm and experts; a refusal of either that depends on the moment (a
    graph capture before the first eager call) is asked again, any other keeps the layer's next rows with vLLM."""
    calls = []
    owned, zeroing = Op(owned_reason), Op(FallbackReason.NOT_MEASURED)
    monkeypatch.setattr(api, "muse_spark_moe_owned", owned)
    monkeypatch.setattr(api, "muse_spark_moe", zeroing)
    originals = {
        DEFER_NORM: lambda x, *_: calls.append("norm") or x,
        EXPERTS_APPLY: lambda *_: calls.append("experts"),
    }
    monkeypatch.setattr(api, "original", originals.get)
    step = owned_step()
    assert run_step(step) == (step.hidden_states, None)
    assert calls == ["norm", "experts"] and len(owned.calls) == len(zeroing.calls) == 1
    again = run_step(step)
    if is_remembered:
        assert again == (FallbackReason.OUT_OF_CONTRACT, None) and len(owned.calls) == 1
    else:
        assert again == (step.hidden_states, None) and len(owned.calls) == 2


def test_the_owned_ops_schemas_serve_8192_rows_and_none_of_the_moe_tails():
    assert api.moe_owned.committed_rows() == {8192}
    assert api.moe_owned.committed_rows().isdisjoint(api.moe_tail.committed_rows())


def test_the_rows_gathered_as_mxfp4_are_a_step_the_owned_op_serves_on_pooled_rows_too():
    """A token-sharded step's first run of a size is on the pooled rows, and tells whether the owned experts serve
    it: the schemas of MXFP4 rows serve no step those of pooled rows do not, 1024 rows a rank of TP8."""
    assert api.moe_owned.committed_mxfp4_rows() == {8192} <= api.moe_owned.committed_rows()
    assert api.row_quant.committed_rows() == {8192 // 8}


@pytest.mark.parametrize(
    "path", committed_schema_paths(op_dir(MUSE_SPARK_MOE_OWNED.op_package)), ids=lambda path: path.parent.name
)
def test_the_owned_experts_kernel_sizes_its_launches_for_every_route(path):
    """Its layout module (integer arithmetic only), read from the committed schema's own sources (the schema of
    rows that arrive pooled and the one of rows that arrive as MXFP4 each carry their kernel), at the row counts
    the schema declares: the routing kernel's grid takes every route pair once; the row tiles hold the rank's
    routes however they fall on its experts; and the scratch regions are apart, each as large as what is indexed.
    With the next rank's experts beside the rank's own the kernel has as many slots again."""
    schema = json.loads(path.read_text(encoding="utf-8"))
    sources = {source["path"]: source["content"] for source in schema["kernel"]["sources"]}
    rows = sorted(w["axes"]["n_tokens"] for w in schema["workloads"])
    layout = types.ModuleType("muse_spark_moe_owned_layout")
    exec(sources["layout.py"], layout.__dict__)  # noqa: S102
    pooled, inter, experts, topk = 4096, 4096, 32, 8
    for n in rows:
        assert layout.capacity(n) == n and layout.capacity(n - 1) == n and layout.capacity(n + 1) == n + 256
        routes = layout.capacity(n) * topk
        assert routes > layout.MIN_ROUTES
        per_group = layout.ROUTE_CHUNKS * 1024
        assert (
            (layout.route_grid(routes) - 1) * per_group < 2 * routes <= layout.route_grid(routes) * per_group
        )
        for slots in (experts, 2 * experts):
            tiles = layout.max_tiles(routes, slots)
            # every route on one expert, spread evenly, and one route on all experts but the last
            for counts in (
                [routes] + [0] * (slots - 1),
                [routes // slots] * slots,
                [1] * (slots - 1) + [routes - slots + 1],
            ):
                assert sum(-(-count // layout.BM) for count in counts) <= tiles
            offsets, total = layout.scratch(routes, pooled, inter, slots)
            sizes = [
                slots * 4,
                slots * 2 * routes * 4,
                tiles * 4,
                tiles * 4,
                4,
                tiles * layout.BM * pooled // 2,
                tiles * layout.BM * pooled // 32,
                tiles * layout.BM * inter // 2,
                tiles * layout.BM * inter // 32,
                layout.SLOT_MAP * 4,
            ]
            ends = [offset + size for offset, size in zip(offsets, sizes, strict=True)]
            assert offsets[0] == 0 and all(offset % 256 == 0 for offset in offsets)
            assert (
                all(end <= start for end, start in zip(ends, offsets[1:], strict=False)) and ends[-1] <= total
            )
        # a step's slot of every expert of the group and of the always-masked entry
        assert layout.SLOT_MAP >= 8 * experts + 1
