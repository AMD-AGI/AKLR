# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang's native MXFP8 MoE (fused_moe_mxfp8_native, sglang 1.0.0, gfx950) to AKLR's mxfp8_moe_swiglu_oai:
where the route is hooked, what it hands the op, with and without expert parallelism, and which calls stay with
SGLang. The tensors are small: the route leaves shapes, dtypes and the SwiGLU's constants to the op's
dispatcher, here a stand-in op."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mxfp8_moe import api
from aklr.plugins.sglang.layers.mxfp8_moe.contract import MXFP8_MOE_SWIGLU_OAI

TARGET = "sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95.fused_moe_mxfp8_native"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route

TOKENS, HIDDEN, EXPERTS, INTER, TOPK = 4, 256, 8, 128, 4
# MiniMax-M3's SwiGLU as SGLang's fused_experts_mxfp8 passes it: gemm1_alpha, beta 1, gemm1_clamp_limit
SWIGLU = {"alpha": 1.702, "beta": 1.0, "limit": 7.0}
# expert parallelism: this rank's experts of an 8-rank group, as SGLang's standard dispatcher hands the ids
RANKS = 8


class Op:
    """The op's api: records each call, returns ``result`` or a share of ones."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.result is not None:
            return self.result
        return torch.ones_like(args[0])


def tensors(ranks=1):
    """fused_moe_mxfp8_native's tensors as SGLang's Triton runner hands them over: the rows, the experts' fp8
    weights with their e8m0 scales as bytes, the top-k weights, and the ids: this rank's without expert
    parallelism; over ``ranks`` ranks, the first rank's local ids and -1 for the other ranks' experts."""
    gen = torch.Generator().manual_seed(5)
    ids = torch.stack([torch.randperm(EXPERTS * ranks, generator=gen)[:TOPK] for _ in range(TOKENS)])
    ids = torch.where(ids < EXPERTS, ids, -1).to(torch.int32)
    return (
        torch.randn(TOKENS, HIDDEN, generator=gen).to(torch.bfloat16),
        torch.zeros(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.float8_e4m3fn),
        torch.full((EXPERTS, 2 * INTER, HIDDEN // 32), 127, dtype=torch.uint8),
        torch.zeros(EXPERTS, HIDDEN, INTER, dtype=torch.float8_e4m3fn),
        torch.full((EXPERTS, HIDDEN, INTER // 32), 127, dtype=torch.uint8),
        torch.rand(TOKENS, TOPK, generator=gen),
        ids,
    )


@pytest.fixture
def sglang(monkeypatch):
    """The op replaced by a recording one; SGLang's runtime guards that keep a MoE on SGLang off, its switch
    of the fused SwiGLU-quantize (``sglang.srt.environ``, read at each call) as ``fused`` says, and the size
    of its expert-parallel group as ``ranks`` says, where SGLang 1.0.0 has it, as 0.5.23 did: in
    ``sglang.srt.distributed.parallel_state`` only, since the package's star import leaves out the deprecated
    ``get_moe_expert_parallel_world_size``."""
    op, fused, ranks = Op(), [False], [RANKS]
    monkeypatch.setattr(api, "mxfp8_moe_swiglu_oai", op)
    monkeypatch.setattr(api.moe_blocks, "runtime_falls_back", lambda: False)
    environ = ModuleType("sglang.srt.environ")
    environ.envs = SimpleNamespace(SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8=SimpleNamespace(get=lambda: fused[0]))
    monkeypatch.setitem(sys.modules, environ.__name__, environ)
    distributed = ModuleType("sglang.srt.distributed")
    parallel_state = ModuleType("sglang.srt.distributed.parallel_state")
    parallel_state.get_moe_expert_parallel_world_size = lambda: ranks[0]
    distributed.parallel_state = parallel_state
    monkeypatch.setitem(sys.modules, distributed.__name__, distributed)
    monkeypatch.setitem(sys.modules, parallel_state.__name__, parallel_state)
    return SimpleNamespace(op=op, fused=fused, ranks=ranks)


def point_of(args, kwargs):
    """The contract's own key of an op call, as a Point (no device check on the CPU), and the key."""
    names = [p.name for p in MXFP8_MOE_SWIGLU_OAI.api_params]
    call = dict(zip(names, args, strict=False)) | kwargs | {"out": None}
    codec = FastKeyCodec.from_contract(MXFP8_MOE_SWIGLU_OAI)
    key = FastKeyFnGenerator(codec, None).generate()
    return codec.to_point(key(call)), key, call


def test_the_route_is_hooked_on_sglang_1_0_0s_native_mxfp8_moe():
    assert DECLARED.versions == ("1.0.0",) and not DECLARED.around


def test_the_route_takes_sglangs_parameters():
    """fused_moe_mxfp8_native's signature on sglang 1.0.0; test_hook.py checks it on an installed SGLang."""
    positional, keyword = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    empty = inspect.Parameter.empty
    tensor_names = ("hidden_states", "w13", "w13_scale", "w2", "w2_scale", "topk_weights", "topk_ids")
    assert [(p.name, p.kind, p.default) for p in inspect.signature(ROUTE).parameters.values()] == [
        *((name, positional, empty) for name in tensor_names),
        ("alpha", keyword, empty),
        ("beta", keyword, empty),
        ("limit", keyword, empty),
        ("no_combine", keyword, False),
        ("expert_map", keyword, None),
        ("sanitize_topk_ids", keyword, True),
    ]


def test_a_served_call_hands_sglangs_tensors_and_swiglu_to_the_op(sglang):
    given = tensors()
    out = ROUTE(*given, **SWIGLU, sanitize_topk_ids=False)
    ((args, kwargs),) = sglang.op.calls
    assert all(a is b for a, b in zip(args, given, strict=True))
    assert kwargs == {"ep_size": 1, "swiglu_alpha": 1.702, "swiglu_beta": 1.0, "swiglu_limit": 7.0}
    assert torch.equal(out, torch.ones(TOKENS, HIDDEN, dtype=torch.bfloat16))


def test_an_expert_parallel_call_hands_the_ranks_ids_and_the_groups_size_to_the_op(sglang):
    """Under expert parallelism SGLang's runner passes sanitize_topk_ids: the ids it hands over are already
    this rank's, -1 for another rank's expert. The op takes them as they are, with the group's size."""
    given = tensors(RANKS)
    assert (given[-1] == -1).any()
    ROUTE(*given, **SWIGLU, sanitize_topk_ids=True)
    ((args, kwargs),) = sglang.op.calls
    assert all(a is b for a, b in zip(args, given, strict=True))
    assert kwargs == {"ep_size": RANKS, "swiglu_alpha": 1.702, "swiglu_beta": 1.0, "swiglu_limit": 7.0}


@pytest.mark.parametrize("ranks", [1, RANKS], ids=["ep1", "ep8"])
def test_the_routes_call_is_a_point_of_the_contract_with_minimax_m3s_swiglu_alone(sglang, ranks):
    """The contract's own key reads the route's call, SGLang's scale bytes included, as a Point (no device
    check on the CPU), the group's size an attr; a SwiGLU other than gpt-oss's and MiniMax-M3's (an alpha
    that is not float32's 1.702), or one not clamped, is out of it."""
    ROUTE(*tensors(ranks), **SWIGLU, sanitize_topk_ids=ranks > 1)
    ((args, kwargs),) = sglang.op.calls
    point, key, call = point_of(args, kwargs)
    assert point.axes == {
        "n_tokens": TOKENS,
        "model_dim": HIDDEN,
        "n_experts": EXPERTS,
        "inter_dim": INTER,
        "topk": TOPK,
    }
    assert point.attrs == {"ep_size": ranks}
    assert point.dtypes["w13_scale"] == point.dtypes["w2_scale"] == "float8_e8m0"
    assert key(call | {"swiglu_alpha": 1.7020000219345093}) is not None
    others = (
        {"swiglu_limit": None},
        {"swiglu_limit": 10.0},
        {"swiglu_alpha": 1.0},
        {"swiglu_alpha": 1.7021},
        {"swiglu_beta": 0.0},
        {"ep_size": 3},
    )
    for other in others:
        assert key(call | other) is None, other


@pytest.mark.parametrize(
    "setup",
    ["no_combine", "expert_map", "sanitized_ids_on_one_rank", "runtime", "fused_swiglu_quantize"],
)
def test_a_call_the_op_does_not_compute_stays_with_sglang(sglang, monkeypatch, setup):
    """The routes' outputs apart, global ids mapped through an expert map, ids SGLang sanitizes without
    expert parallelism (no -1 the op describes), SGLang's runtime guards of the MoE routes, and SGLang's fused
    SwiGLU-quantize, which skips the bf16 rounding of the SwiGLU's output."""
    options = {"sanitize_topk_ids": False}
    if setup == "no_combine":
        options["no_combine"] = True
    elif setup == "expert_map":
        options["expert_map"] = torch.arange(EXPERTS, dtype=torch.int32)
    elif setup == "sanitized_ids_on_one_rank":
        options["sanitize_topk_ids"] = True
        sglang.ranks[0] = 1
    elif setup == "runtime":
        monkeypatch.setattr(api.moe_blocks, "runtime_falls_back", lambda: True)
    else:
        sglang.fused[0] = True
    assert ROUTE(*tensors(), **SWIGLU, **options) is FallbackReason.OUT_OF_CONTRACT
    assert sglang.op.calls == []


def test_the_ops_fallback_goes_back_to_sglang(sglang, monkeypatch):
    monkeypatch.setattr(api, "mxfp8_moe_swiglu_oai", Op(FallbackReason.NO_WORKLOAD))
    assert ROUTE(*tensors(), **SWIGLU, sanitize_topk_ids=False) is FallbackReason.NO_WORKLOAD
