# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE finalize on vLLM: the route on the prepare-finalize's call that runs an eager step's finalize as
one op call on the rank's routes, with the mask the experts' route parked beside their output; vLLM's own finalize
wherever the op does not serve; and the two together with the experts that write the rank's own routes only."""

import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark.moe_finalize import api
from aklr.plugins.vllm.models.muse_spark.moe_finalize.contract import MUSE_SPARK_MOE_FINALIZE

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
FINALIZE = DECLARED[
    "vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep.MoEPrepareAndFinalizeNoDPEPModular.finalize"
]
# the experts' routes (muse_spark.api), for the steps that go through both
DEFER_NORM = DECLARED["vllm.models.muse_spark.amd.model.fused_rmsnorm_expand"]
EXPERTS_APPLY = DECLARED["vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterRouteExperts.apply"]
FINALIZE_IMPL = DECLARED[
    "vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterRouteExperts.finalize_weight_and_reduce_impl"
]
N, TOPK, POOLED, EXPERTS = 32, 8, 64, 17
BF16 = torch.bfloat16


class Op:
    """The op as the route sees it: its calls, and what it answers (``reason``: None when it serves)."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.reason if self.reason is not None else kwargs["out"]


class Experts:
    """vLLM's MuseSparkAiterRouteExperts after the experts' route: its route output and the experts' mask parked;
    ``taken``: what was taken of them."""

    def __init__(self, routed, mask):
        self._route_output, self._route_expert_map = routed, mask
        self.taken = []

    def take_route_output(self):
        self.taken.append("output")
        return self._route_output

    def _take_route_expert_map(self):
        self.taken.append("mask")
        return self._route_expert_map


def reducer_of(experts):
    """vLLM's MuseSparkTopKWeightAndReduce for the experts: the post-expert norm weight first, no vLLM expert map."""
    norm = SimpleNamespace(
        weight=torch.ones(POOLED, dtype=BF16),
        has_weight=True,
        applies_weight_before_norm=True,
        variance_epsilon=1e-8,
        fused_gain_center=1.0,
    )
    return SimpleNamespace(
        take_route_output=experts.take_route_output,
        take_route_expert_map=None,
        pre_norm_all_reduce=False,
        fused_norm=norm,
    )


@pytest.fixture
def step(monkeypatch):
    """An eager step of N rows on an EP8 group: no graph is being captured; the MoE tail's schemas serve 8 and 16
    rows; the op serves (``step.op``)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_ep_group = lambda: SimpleNamespace(world_size=8)
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(api.moe_tail, "committed_rows", lambda: frozenset({8, 16}))
    op = Op()
    monkeypatch.setattr(api, "muse_spark_moe_finalize", op)
    routed = torch.zeros(N * TOPK, POOLED, dtype=BF16)
    mask = torch.zeros(EXPERTS, dtype=torch.int32)
    experts = Experts(routed, mask)
    return SimpleNamespace(
        op=op,
        routed=routed,
        mask=mask,
        experts=experts,
        reducer=reducer_of(experts),
        output=torch.empty(N, POOLED, dtype=BF16),
        topk_weights=torch.ones(N, TOPK),
        topk_ids=torch.zeros(N, TOPK, dtype=torch.int32),
        apply_router_weight_on_input=False,
    )


def finalize(step):
    """FusedMoEKernelModularImpl._finalize's call of the prepare-finalize."""
    return FINALIZE(
        object(),
        step.output,
        torch.empty(0),
        step.topk_weights,
        step.topk_ids,
        step.apply_router_weight_on_input,
        step.reducer,
    )


def test_an_eager_finalize_is_the_op_on_the_ranks_routes(step):
    """The op takes the parked route output by row and route, the router weights, the routes' experts, the experts'
    mask and the norm, writes vLLM's output buffer, and the parked output and mask are taken as vLLM's would be."""
    assert finalize(step) is None
    ((args, kwargs),) = step.op.calls
    routed, topk_weights, topk_ids, mask, weight = args
    assert routed.shape == (N, TOPK, POOLED) and routed.data_ptr() == step.routed.data_ptr()
    assert topk_weights is step.topk_weights and topk_ids is step.topk_ids and mask is step.mask
    assert weight is step.reducer.fused_norm.weight
    assert kwargs == {"ep_size": 8, "eps": 1e-8, "gain_center": 1.0, "out": step.output}
    assert step.experts.taken == ["output", "mask"]


class ServedExperts(Experts):
    """vLLM's MuseSparkAiterRouteExperts of an expert-parallel MoE without tensor parallelism, MXFP4, as the experts'
    route reads it, parking and handing over its route output as vLLM's does (``_RouteOutputHandoff``)."""

    def __init__(self):
        super().__init__(None, None)
        self.moe_config = SimpleNamespace(
            hidden_dim_unpadded=POOLED,
            intermediate_size_per_partition=8,
            intermediate_size_per_partition_unpadded=8,
            intermediate_pad=None,
            moe_parallel_config=SimpleNamespace(tp_size=1),
        )
        self.quant_config = SimpleNamespace(
            use_mxfp4_w4a4=True, w1_bias=None, w2_bias=None, w1_scale=object(), w2_scale=object()
        )

    def _park_route_output(self, output, expert_map=None):
        self._route_output, self._route_expert_map = output, expert_map

    def take_route_output(self):
        output, self._route_output = self._route_output, None
        self.taken.append("output")
        return output

    def _take_route_expert_map(self):
        expert_map, self._route_expert_map = self._route_expert_map, None
        self.taken.append("mask")
        return expert_map

    def finalize_weight_and_reduce_impl(self):
        """vLLM's: the reducer of aiter's experts, which takes the route output and no expert map."""
        return reducer_of(self)


@pytest.mark.parametrize("reason", [None, FallbackReason.NOT_MEASURED], ids=["served", "declined"])
def test_the_routes_muse_spark_moe_owned_wrote_reach_the_finalize(monkeypatch, step, reason):
    """A step through the experts' route with muse_spark_moe_owned serving, vLLM's reducer for it, and this route:
    the op takes the buffer the experts wrote and their mask, and vLLM's expert map is never asked for; where the
    op declines, the buffer stays parked and vLLM's finalize gets the expert map made from the mask."""
    muse_spark = api.muse_spark
    owned_calls = []

    def owned(*args, **kwargs):
        owned_calls.append(args)
        return torch.empty(0, dtype=torch.int32)

    step.op.reason = reason
    monkeypatch.setattr(muse_spark, "muse_spark_moe_owned", owned)
    monkeypatch.setattr(muse_spark.moe_owned, "committed_rows", lambda: frozenset({N}))
    monkeypatch.setattr(
        muse_spark, "original", {FINALIZE_IMPL: ServedExperts.finalize_weight_and_reduce_impl}.get
    )
    experts, weight = ServedExperts(), torch.ones(POOLED, dtype=BF16)
    pooled = torch.zeros(N, POOLED, dtype=BF16)
    mask = torch.tensor([1, 0, 1] + [0] * (EXPERTS - 3), dtype=torch.int32)
    assert DEFER_NORM(pooled, weight, 1e-6, 1.0, False, TOPK) is pooled
    served = EXPERTS_APPLY(
        experts,
        step.routed,
        pooled,
        object(),
        object(),
        step.topk_weights,
        step.topk_ids,
        SimpleNamespace(name="SILU"),
        EXPERTS,
        mask,
        None,
        None,
        object(),
        object(),
        None,
        False,
    )
    assert served is None and len(owned_calls) == 1
    assert owned_calls[0][8].data_ptr() == step.routed.data_ptr()
    step.experts, step.reducer = experts, FINALIZE_IMPL(experts)
    assert finalize(step) is reason
    ((args, _),) = step.op.calls
    assert args[0].data_ptr() == step.routed.data_ptr() and args[3] is mask
    if reason is None:
        assert experts.taken == ["output", "mask"]
        assert experts.take_route_output() is None
    else:
        # vLLM's finalize runs next: MuseSparkTopKWeightAndReduce.apply takes the output and the map
        assert experts.taken == []
        assert step.reducer.take_route_output().data_ptr() == step.routed.data_ptr()
        assert step.reducer.take_route_expert_map().tolist() == [0, -1, 1] + [-1] * (EXPERTS - 3)


@pytest.mark.parametrize(
    "case",
    [
        "captured",
        "moe_tail_rows",
        "router_weight_on_input",
        "reduced_before_the_norm",
        "weight_after_the_norm",
        "vllm_expert_map",
        "no_output",
        "no_parked_mask",
        "another_reducer",
    ],
)
def test_a_finalize_the_op_does_not_serve_stays_with_vllm(monkeypatch, step, case):
    """vLLM's finalize runs, with the parked output and mask left for it."""
    if case == "captured":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif case == "moe_tail_rows":
        step.topk_ids = torch.zeros(16, TOPK, dtype=torch.int32)
    elif case == "router_weight_on_input":
        step.apply_router_weight_on_input = True
    elif case == "reduced_before_the_norm":
        step.reducer.pre_norm_all_reduce = True
    elif case == "weight_after_the_norm":
        step.reducer.fused_norm.applies_weight_before_norm = False
    elif case == "vllm_expert_map":
        step.reducer.take_route_expert_map = lambda: None
    elif case == "no_output":
        step.output = None
    elif case == "no_parked_mask":
        step.experts = Experts(step.routed, None)
        step.reducer.take_route_output = step.experts.take_route_output
    else:
        step.reducer = SimpleNamespace(apply=lambda **_: None)
    assert finalize(step) is FallbackReason.OUT_OF_CONTRACT
    assert step.op.calls == [] and step.experts.taken == []


def test_a_finalize_the_dispatcher_declines_stays_with_vllm(monkeypatch, step):
    declining = Op(FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api, "muse_spark_moe_finalize", declining)
    assert finalize(step) is FallbackReason.NOT_QUALIFIED
    assert len(declining.calls) == 1 and step.experts.taken == []


def _kernel_sources():
    """The sources of the op's one committed schema and its workloads' row counts."""
    (path,) = committed_schema_paths(op_dir(MUSE_SPARK_MOE_FINALIZE.op_package))
    schema = json.loads(path.read_text(encoding="utf-8"))
    sources = {source["path"]: source["content"] for source in schema["kernel"]["sources"]}
    return sources, sorted(w["axes"]["n_tokens"] for w in schema["workloads"])


@pytest.mark.parametrize(
    ("pooled", "block", "warps"), [(4096, 4096, 4), (64, 64, 4), (8192, 8192, 8), (4224, 8192, 8)]
)
def test_the_finalize_kernel_launches_one_program_a_row(monkeypatch, pooled, block, warps):
    """Its launcher, read from the committed schema's own source with Triton replaced: one launch of a program a
    row over the whole pooled width, the strides of the tensors as they are, and no launch for a step of no rows."""
    sources, rows = _kernel_sources()
    assert rows == [752, 8192]
    launches = []

    class Jitted:
        def __getitem__(self, grid):
            return lambda *args, **constants: launches.append((grid, args, constants))

    triton = types.ModuleType("triton")
    triton.jit = lambda fn: Jitted()
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    triton.language = types.ModuleType("triton.language")
    triton.language.constexpr = int
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    kernel = types.ModuleType("muse_spark_moe_finalize_kernel")
    exec(sources["kernel.py"], kernel.__dict__)  # noqa: S102
    call = {
        "routed": torch.zeros(6, TOPK, pooled, dtype=BF16)[::2],
        "topk_weights": torch.ones(3, TOPK),
        "topk_ids": torch.zeros(3, TOPK, dtype=torch.int32),
        "expert_mask": torch.zeros(EXPERTS, dtype=torch.int32),
        "norm_weight": torch.ones(pooled, dtype=BF16),
        "ep_size": 8,
        "eps": 1e-8,
        "gain_center": 1.0,
        "out_dtype": BF16,
        "out": torch.empty(3, pooled, dtype=BF16),
    }
    kernel.run(**call)
    ((grid, args, constants),) = launches
    assert grid == (3,)
    assert args[:6] == tuple(call[name] for name in list(call)[:5]) + (call["out"],)
    assert args[6:] == (1e-8, 1.0, 2 * TOPK * pooled, pooled, TOPK, TOPK, pooled)
    assert constants == {"TOPK": TOPK, "H": pooled, "BLOCK_H": block, "num_warps": warps}
    kernel.run(**{**call, "routed": call["routed"][:0]})
    assert len(launches) == 1
