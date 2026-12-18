# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block on vLLM (MiniMaxM3MoE.forward) to AKLR's minimax_m3_mxfp4_moe: where the route is hooked,
what it hands the op and vLLM's all-reduce, which layers go back to vLLM, and how it keeps vLLM's workspace as large
as vLLM's own experts would make it.

The layers here are small: the route leaves shapes to the op's dispatcher, which the fake op stands in for."""

import inspect
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.block_sparse_moe import api
from aklr.plugins.vllm.models.minimax_m3.block_sparse_moe.contract import MINIMAX_M3_MXFP4_MOE

MODEL = "vllm.models.minimax_m3.amd.model"
CALLEE = f"{MODEL}.MiniMaxM3MoE.forward"
(DECLARED,) = (declared for declared in hook.routes() if declared.callee == CALLEE)
ROUTE = DECLARED.route

HIDDEN, EXPERTS, INTER, TOPK = 256, 8, 256, 4
BF16 = torch.bfloat16


class GroupedTopKRouter(SimpleNamespace):
    """vLLM's router, by its class's name."""


class FusedTopKBiasRouter(SimpleNamespace):
    """Another of vLLM's routers, by its class's name."""


def layer(tp_size=4, inter=INTER):
    """MiniMaxM3MoE as the route reads it on a TP rank, shrunk: the gate (float32), the layer's correction bias, the
    shared expert fused into the runner's experts by aiter's grouped top-k, aiter's W4A4 MXFP4 experts shuffled for
    it (fp4 and e8m0 bytes, the scales' columns padded to 8 as aiter's e8m0_shuffle stores them), gpt-oss's SwiGLU
    clamped at 7, the runner's all-reduce of the rank's share."""
    gen = torch.Generator().manual_seed(3)
    bias = torch.nn.Parameter(torch.randn(EXPERTS, generator=gen), requires_grad=False)
    w13 = torch.zeros(EXPERTS + 1, 2 * inter, HIDDEN // 2, dtype=torch.uint8)
    w2 = torch.zeros(EXPERTS + 1, HIDDEN, inter // 2, dtype=torch.uint8)
    w13.is_shuffled = w2.is_shuffled = True
    experts = SimpleNamespace(
        w13_weight=w13,
        w13_weight_scale=torch.full((EXPERTS + 1, 2 * inter, HIDDEN // 32), 127, dtype=torch.uint8),
        w2_weight=w2,
        w2_weight_scale=torch.full((EXPERTS + 1, HIDDEN, -(-inter // 256) * 8), 127, dtype=torch.uint8),
        quant_method=SimpleNamespace(
            is_monolithic=False,
            mxfp4_backend=SimpleNamespace(value="AITER_MXFP4_MXFP4"),
            moe_kernel=SimpleNamespace(output_is_reduced=lambda: False),
        ),
    )
    router = GroupedTopKRouter(
        top_k=TOPK,
        scoring_func="sigmoid",
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        e_score_correction_bias=bias,
        num_fused_shared_experts=1,
        routed_scaling_factor=2.0,
        skip_padding=False,
        eplb_state=None,
        capture_fn=None,
    )
    config = SimpleNamespace(
        hidden_dim=HIDDEN,
        tp_size=tp_size,
        dp_size=1,
        pcp_size=1,
        ep_size=1,
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        has_bias=False,
        is_lora_enabled=False,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    runner = SimpleNamespace(
        moe_config=config,
        router=router,
        routed_experts=experts,
        gate=None,
        routed_input_transform=None,
        routed_output_transform=None,
        shared_experts=None,
        routed_scaling_factor=1.0,
        activation=SimpleNamespace(value="swigluoai_uninterleave"),
    )
    return SimpleNamespace(
        gate=SimpleNamespace(weight=torch.nn.Parameter(torch.randn(EXPERTS, HIDDEN, generator=gen))),
        e_score_correction_bias=bias,
        is_fused_shared_expert_enabled=True,
        use_aiter_moe_fse=True,
        experts=runner,
    )


def rows(n=4):
    return torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(n)).to(BF16)


class Op:
    """The op as the route sees it: its calls, and its out (ones), or the reason its dispatcher declines with."""

    def __init__(self):
        self.calls, self.reason = [], None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return torch.ones(args[0].shape[0], HIDDEN, dtype=BF16)


class Workspace:
    """vLLM's workspace manager as the route reads it: whether it is locked, and the requests it was asked for."""

    def __init__(self):
        self.locked, self.asked = False, []

    def is_locked(self):
        return self.locked

    def get_simultaneous(self, *shapes_and_dtypes):
        self.asked.append(shapes_and_dtypes)


@pytest.fixture
def vllm(monkeypatch):
    """The op; vLLM's all-reduce over the TP group, which doubles the rank's share and records it (``reduced``);
    vLLM's environment (not batch-invariant); its workspace manager, not set up until a test says so."""
    op = Op()
    monkeypatch.setattr(api, "minimax_m3_mxfp4_moe", op)
    reduced = []

    def all_reduce(x):
        reduced.append(x)
        return 2 * x

    package = types.ModuleType("vllm")
    package.envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    distributed = types.ModuleType("vllm.distributed")
    distributed.tensor_model_parallel_all_reduce = all_reduce
    workspace = types.ModuleType("vllm.v1.worker.workspace")
    manager, ready = Workspace(), []
    workspace.is_workspace_manager_initialized = lambda: bool(ready)
    workspace.current_workspace_manager = lambda: manager
    for name, module in (
        ("vllm", package),
        ("vllm.distributed", distributed),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.worker", types.ModuleType("vllm.v1.worker")),
        ("vllm.v1.worker.workspace", workspace),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(op=op, reduced=reduced, envs=package.envs, workspace=manager, ready=ready)


def test_the_route_is_hooked_where_the_decoder_layer_calls_its_moe_on_vllm_0_35_0():
    assert DECLARED.caller == f"{MODEL}.MiniMaxM3DecoderLayer.forward"
    assert DECLARED.versions == ("0.35.0",)


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(ROUTE).parameters) == ["self", "hidden_states", "shared_prequant"]


def test_a_served_layer_hands_vllms_tensors_to_the_op_and_all_reduces_its_share(vllm):
    moe, x = layer(), rows()
    out = ROUTE(moe, x)
    ((args, kwargs),) = vllm.op.calls
    experts = moe.experts.routed_experts
    assert args[0].data_ptr() == x.data_ptr() and args[0].shape == x.shape
    assert args[1].data_ptr() == moe.gate.weight.data_ptr()
    assert args[2].data_ptr() == moe.e_score_correction_bias.data_ptr()
    # the experts' weights as vLLM holds them: the layout facts are on these objects
    held = (experts.w13_weight, experts.w13_weight_scale, experts.w2_weight, experts.w2_weight_scale)
    assert all(given is weight for given, weight in zip(args[3:7], held, strict=True))
    assert args[7] == TOPK
    assert kwargs == {"routed_scaling_factor": 2.0, "swiglu_limit": 7.0}
    (share,) = vllm.reduced
    assert torch.equal(out, 2 * share) and out.shape == x.shape


def test_one_rank_keeps_its_share(vllm):
    out = ROUTE(layer(tp_size=1), rows())
    assert vllm.reduced == [] and torch.equal(out, torch.ones(4, HIDDEN, dtype=BF16))


# vLLM 0.35.0 at TP4 (MiniMax-M3's 768 per rank) and at TP8 (384, whose 12 down-projection scale columns aiter pads
# to 16), shrunk
@pytest.mark.parametrize("inter", [INTER, 384])
def test_the_routes_call_is_a_point_of_the_contract_with_minimax_m3s_constants_alone(vllm, inter):
    """The contract's own key reads the route's call as a Point of its shuffled layout (no device check on the
    CPU); a routed scale or a SwiGLU limit other than MiniMax-M3's, which the kernels compute with, is out of it."""
    ROUTE(layer(inter=inter), rows())
    ((args, kwargs),) = vllm.op.calls
    names = [p.name for p in MINIMAX_M3_MXFP4_MOE.api_params]
    call = dict(zip(names, args, strict=False)) | kwargs | {"out_dtype": None, "out": None}
    codec = FastKeyCodec.from_contract(MINIMAX_M3_MXFP4_MOE)
    key = FastKeyFnGenerator(codec, None).generate()
    point = codec.to_point(key(call))
    assert point.layout_variant_name == "shuffled_16x16" and point.attrs == {"topk": TOPK}
    assert point.axes == {"n_tokens": 4, "model_dim": HIDDEN, "n_routed": EXPERTS, "inter_dim": inter}
    assert MINIMAX_M3_MXFP4_MOE.domain.contains(point)
    assert key(call | {"routed_scaling_factor": 2.5}) is None
    assert key(call | {"swiglu_limit": 10.0}) is None


def change(moe, case):
    """``moe`` as vLLM builds it for another setup, by ``case``."""
    runner = moe.experts
    config, router, method = runner.moe_config, runner.router, runner.routed_experts.quant_method
    if case == "fse_off":
        moe.is_fused_shared_expert_enabled = False
    elif case == "fse_by_vllms_router":
        moe.use_aiter_moe_fse = False
    elif case == "runner_gate":
        runner.gate = object()
    elif case == "latent":
        runner.routed_input_transform = object()
    elif case == "shared_experts":
        runner.shared_experts = object()
    elif case == "scale_on_output":
        runner.routed_scaling_factor = 2.0
    elif case == "padded":
        config.hidden_dim = 2 * HIDDEN
    elif case == "expert_parallel":
        config.ep_size = 4
    elif case == "sequence_parallel":
        config.is_sequence_parallel = True
    elif case == "all_reduce_skipped":
        config.skip_final_all_reduce = True
    elif case == "reduced_by_experts":
        method.moe_kernel = SimpleNamespace(output_is_reduced=lambda: True)
    elif case == "monolithic":
        method.is_monolithic = True
    elif case == "w4a16":
        method.mxfp4_backend = SimpleNamespace(value="AITER_MXFP4_BF16")
    elif case == "fp8_experts":
        del method.mxfp4_backend  # another quant method has no MXFP4 backend
    elif case == "bias":
        config.has_bias = True
    elif case == "lora":
        config.is_lora_enabled = True
    elif case == "silu":
        runner.activation = SimpleNamespace(value="silu")
    elif case == "alpha":
        config.swiglu_alpha = 1.0
    elif case == "no_limit":
        config.swiglu_limit = None
    elif case == "router":
        runner.router = FusedTopKBiasRouter(**vars(router))
    elif case == "softmax":
        router.scoring_func = "softmax"
    elif case == "unnormalized":
        router.renormalize = False
    elif case == "groups":
        router.num_expert_group = router.topk_group = 2
    elif case == "other_bias":
        router.e_score_correction_bias = torch.zeros(EXPERTS)
    elif case == "no_fused_shared":
        router.num_fused_shared_experts = 0
    elif case == "eplb":
        router.eplb_state = object()
    elif case == "capture":
        router.capture_fn = print
    elif case == "another_runner":
        del runner.moe_config  # a runner this route does not know
    return moe


@pytest.mark.parametrize(
    "case",
    [
        "fse_off",
        "fse_by_vllms_router",
        "runner_gate",
        "latent",
        "shared_experts",
        "scale_on_output",
        "padded",
        "expert_parallel",
        "sequence_parallel",
        "all_reduce_skipped",
        "reduced_by_experts",
        "monolithic",
        "w4a16",
        "fp8_experts",
        "bias",
        "lora",
        "silu",
        "alpha",
        "no_limit",
        "router",
        "softmax",
        "unnormalized",
        "groups",
        "other_bias",
        "no_fused_shared",
        "eplb",
        "capture",
        "another_runner",
    ],
)
def test_a_layer_whose_forward_is_not_the_ops_stays_with_vllm(vllm, case):
    assert ROUTE(change(layer(), case), rows()) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.op.calls == [] and vllm.reduced == []


def test_an_mxfp8_input_of_the_shared_expert_stays_with_vllm(vllm):
    """vLLM quantizes the rows for the shared expert only where the shared expert is a layer of its own."""
    assert ROUTE(layer(), rows(), shared_prequant=object()) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.op.calls == []


def test_a_batch_invariant_vllm_keeps_its_own_layer(vllm):
    vllm.envs.VLLM_BATCH_INVARIANT = True
    assert ROUTE(layer(), rows()) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.op.calls == []


def test_a_layer_the_op_declines_runs_vllms_forward_untouched(vllm):
    vllm.op.reason = FallbackReason.NOT_QUALIFIED
    assert ROUTE(layer(), rows()) is FallbackReason.NOT_QUALIFIED
    assert vllm.reduced == []


def test_until_vllm_locks_its_workspace_each_call_asks_it_for_what_vllms_experts_would(vllm):
    """vLLM's experts ask its workspace for their fused output, [rows, hidden] in the rows' dtype, beside an empty
    buffer, before vLLM captures its graphs and locks the workspace: the route asks the same for each call, served or
    not, so that a later call at rows the op does not serve finds the workspace as large as without the route."""
    moe = layer()
    ROUTE(moe, rows(4))
    assert vllm.workspace.asked == []  # no workspace manager set up yet
    vllm.ready.append(True)
    ROUTE(moe, rows(4))
    vllm.op.reason = FallbackReason.NO_WORKLOAD
    ROUTE(moe, rows(6))
    vllm.workspace.locked = True
    ROUTE(moe, rows(8))
    assert vllm.workspace.asked == [
        (((4 * HIDDEN,), BF16), ((0,), BF16)),
        (((6 * HIDDEN,), BF16), ((0,), BF16)),
    ]
