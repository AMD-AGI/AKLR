# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's mHC pre and post (kernels/ops/layernorm/mhc.py) and its fused post + pre boundary
(deepseek_v4_fused_mhc.py) call aiter's mhc_pre, mhc_post and mhc_fused_post_pre from their own functions; an
aiter without a plugin interface cannot hand those calls to AKLR, so the sglang plugin routes the call sites
themselves to AKLR's mhc_pre, mhc_post and mhc_fused_post_pre. What an op declines stays aiter's.

GLM-5.3-Flash's layer (glm5_next.py) runs the fused boundary only up to 16 tokens, the range sglang measured
aiter's kernel ahead of the separate post and pre; a route around the layer's boundary asks AKLR's
mhc_fused_post_pre above that, and what the op declines there runs as sglang's separate post and pre."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import aiter_mhc, hook

MHC = "sglang.kernels.ops.layernorm.mhc"
FUSED_MHC = "sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
PRE = ROUTES[f"{MHC}._try_aiter_mhc_pre"]
POST = ROUTES[f"{MHC}._try_aiter_mhc_post"]
FUSED = ROUTES[f"{FUSED_MHC}.try_aiter_fused_mhc_post_pre"]
BOUNDARY_TARGET = "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.hc_ffn_post_pre"
BOUNDARY = ROUTES[BOUNDARY_TARGET]
# sglang 1.0.0's _MHC_FUSED_BOUNDARY_MAX_TOKENS
SGLANG_CUT = 16

T, H = 3, 64


class Op:
    """An AKLR op: takes every call, records what it was handed."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def op(monkeypatch, name, result):
    served = Op(result)
    monkeypatch.setattr(aiter_mhc, name, served)
    return served


def pre_call(**changes):
    """sglang's call of its aiter mHC pre: the model's streams, projection and scalars."""
    arguments = {
        "residual": torch.zeros(T, 4, H, dtype=torch.bfloat16),
        "fn": torch.zeros(24, 4 * H),
        "hc_scale": torch.ones(3),
        "hc_base": torch.zeros(24),
        "rms_eps": 1e-5,
        "hc_pre_eps": 2e-6,
        "hc_sinkhorn_eps": 3e-6,
        "hc_post_mult_value": 2.0,
        "sinkhorn_repeat": 20,
        "norm_weight": torch.ones(H, dtype=torch.bfloat16),
        "norm_eps": 4e-5,
    }
    return {**arguments, **changes}


def post_call(**changes):
    """sglang's call of its aiter mHC post: the post mix as (tokens, 4, 1)."""
    arguments = {
        "x": torch.zeros(T, H, dtype=torch.bfloat16),
        "residual": torch.zeros(T, 4, H, dtype=torch.bfloat16),
        "post_layer_mix": torch.ones(T, 4, 1),
        "comb_res_mix": torch.ones(T, 4, 4),
    }
    return {**arguments, **changes}


def fused_call(**changes):
    """sglang's call of its aiter fused post + pre: the post mix as (tokens, 4), one eps for pre and Sinkhorn."""
    arguments = {
        "layer_input": torch.zeros(T, H, dtype=torch.bfloat16),
        "residual": torch.zeros(T, 4, H, dtype=torch.bfloat16),
        "post": torch.ones(T, 4),
        "comb": torch.ones(T, 4, 4),
        "hc_fn": torch.zeros(24, 4 * H),
        "hc_scale": torch.ones(3),
        "hc_base": torch.zeros(24),
        "rms_eps": 1e-5,
        "hc_eps": 2e-6,
        "hc_post_mult": 2.0,
        "sinkhorn_iters": 20,
        "norm_weight": torch.ones(H, dtype=torch.bfloat16),
        "norm_eps": 4e-5,
    }
    return {**arguments, **changes}


def test_a_pre_call_is_aklrs_mhc_pre_and_returns_its_outputs_in_aiters_order(monkeypatch):
    outputs = ("post mix", "comb mix", "layer input")
    served = op(monkeypatch, "mhc_pre", outputs)
    arguments = pre_call()
    assert PRE(**arguments) is outputs
    ((args, kwargs),) = served.calls
    assert [id(a) for a in args] == [
        id(arguments[name]) for name in ("residual", "fn", "hc_scale", "hc_base")
    ]
    assert kwargs.pop("norm_weight") is arguments["norm_weight"]
    assert kwargs == {
        "rms_eps": 1e-5,
        "pre_eps": 2e-6,
        "sinkhorn_eps": 3e-6,
        "post_multiplier": 2.0,
        "sinkhorn_iters": 20,
        "norm_eps": 4e-5,
    }


@pytest.mark.parametrize(
    ("changes", "norm_eps"),
    [
        # sglang's rule for a norm weight without an eps: the streams' rms eps
        ({"norm_eps": None}, 1e-5),
        # aiter's default, which nothing reads without a norm weight
        ({"norm_weight": None, "norm_eps": None}, 1e-6),
    ],
    ids=["a norm weight without an eps", "no norm weight"],
)
def test_a_pre_call_without_a_norm_eps_passes_the_one_aiter_would_run_with(monkeypatch, changes, norm_eps):
    served = op(monkeypatch, "mhc_pre", ("post mix", "comb mix", "layer input"))
    PRE(**pre_call(**changes))
    ((_, kwargs),) = served.calls
    assert kwargs["norm_eps"] == norm_eps
    assert kwargs["norm_weight"] is changes.get("norm_weight", kwargs["norm_weight"])


def test_a_post_call_is_aklrs_mhc_post_into_streams_the_op_allocates(monkeypatch):
    served = op(monkeypatch, "mhc_post", "the new streams")
    arguments = post_call()
    assert POST(**arguments) == "the new streams"
    ((args, kwargs),) = served.calls
    assert [id(a) for a in args] == [
        id(arguments[name]) for name in ("x", "residual", "post_layer_mix", "comb_res_mix")
    ]
    assert kwargs == {}


def test_a_fused_call_is_aklrs_mhc_fused_post_pre_returned_in_sglangs_order(monkeypatch):
    next_post_mix = torch.ones(T, 4, 1)
    served = op(
        monkeypatch, "mhc_fused_post_pre", (next_post_mix, "comb mix", "layer input", "next residual")
    )
    arguments = fused_call()
    next_residual, layer_input, post, comb, norm_fused = FUSED(**arguments)
    assert (next_residual, layer_input, comb, norm_fused) == (
        "next residual",
        "layer input",
        "comb mix",
        True,
    )
    # sglang's (tokens, 4), over the op's (tokens, 4, 1)
    assert post.shape == (T, 4) and post.data_ptr() == next_post_mix.data_ptr()
    ((args, kwargs),) = served.calls
    names = ("layer_input", "residual", "post", "comb", "hc_fn", "hc_scale", "hc_base")
    assert [id(a) for a in args] == [id(arguments[name]) for name in names]
    assert kwargs.pop("norm_weight") is arguments["norm_weight"]
    assert kwargs == {
        "rms_eps": 1e-5,
        "pre_eps": 2e-6,
        "sinkhorn_eps": 2e-6,
        "post_multiplier": 2.0,
        "sinkhorn_iters": 20,
        "norm_eps": 4e-5,
    }


def test_a_fused_call_with_a_tokens_by_4_by_1_post_mix_hands_the_op_tokens_by_4(monkeypatch):
    served = op(
        monkeypatch, "mhc_fused_post_pre", (torch.ones(T, 4, 1), "comb mix", "layer input", "streams")
    )
    post = torch.ones(T, 4, 1)
    FUSED(**fused_call(post=post))
    ((args, _),) = served.calls
    assert args[2].shape == (T, 4) and args[2].data_ptr() == post.data_ptr()


def test_a_fused_call_without_a_norm_weight_reports_the_norm_as_not_applied(monkeypatch):
    served = op(
        monkeypatch, "mhc_fused_post_pre", (torch.ones(T, 4, 1), "comb mix", "layer input", "streams")
    )
    *_, norm_fused = FUSED(**fused_call(norm_weight=None, norm_eps=None))
    assert norm_fused is False
    ((_, kwargs),) = served.calls
    assert kwargs["norm_weight"] is None and kwargs["norm_eps"] == 1e-6


@pytest.mark.parametrize(
    ("route", "name", "call"),
    [(PRE, "mhc_pre", pre_call), (POST, "mhc_post", post_call), (FUSED, "mhc_fused_post_pre", fused_call)],
    ids=["pre", "post", "fused post + pre"],
)
def test_what_the_op_declines_is_the_routes_answer(monkeypatch, route, name, call):
    op(monkeypatch, name, FallbackReason.NO_WORKLOAD)
    assert route(**call()) is FallbackReason.NO_WORKLOAD


def rows_of_a_wider_buffer(*shape, dtype=torch.bfloat16):
    """Every other row of a buffer: the shape sglang passes, not its memory."""
    return torch.zeros(2 * shape[0], *shape[1:], dtype=dtype)[::2]


@pytest.mark.parametrize(
    ("route", "name", "call", "changes"),
    [
        (PRE, "mhc_pre", pre_call, {"residual": rows_of_a_wider_buffer(T, 4, H)}),
        (POST, "mhc_post", post_call, {"x": rows_of_a_wider_buffer(T, H)}),
        (POST, "mhc_post", post_call, {"residual": rows_of_a_wider_buffer(T, 4, H)}),
        (
            POST,
            "mhc_post",
            post_call,
            {"post_layer_mix": rows_of_a_wider_buffer(T, 4, 1, dtype=torch.float32)},
        ),
        (POST, "mhc_post", post_call, {"comb_res_mix": rows_of_a_wider_buffer(T, 4, 4, dtype=torch.float32)}),
        (FUSED, "mhc_fused_post_pre", fused_call, {"layer_input": rows_of_a_wider_buffer(T, H)}),
        (FUSED, "mhc_fused_post_pre", fused_call, {"residual": rows_of_a_wider_buffer(T, 4, H)}),
        (
            FUSED,
            "mhc_fused_post_pre",
            fused_call,
            {"post": rows_of_a_wider_buffer(T, 4, dtype=torch.float32)},
        ),
        (
            FUSED,
            "mhc_fused_post_pre",
            fused_call,
            {"comb": rows_of_a_wider_buffer(T, 4, 4, dtype=torch.float32)},
        ),
        (FUSED, "mhc_fused_post_pre", fused_call, {"post": torch.ones(T, 2, 2)}),
    ],
    ids=[
        "pre: streams",
        "post: x",
        "post: streams",
        "post: post mix",
        "post: comb mix",
        "fused: x",
        "fused: streams",
        "fused: post mix",
        "fused: comb mix",
        "fused: a post mix that is not one weight a stream",
    ],
)
def test_a_call_on_memory_the_kernels_do_not_read_stays_aiters(monkeypatch, route, name, call, changes):
    served = op(monkeypatch, name, "never returned")
    assert route(**call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert served.calls == []


@pytest.mark.parametrize(
    "target",
    [f"{MHC}._try_aiter_mhc_pre", f"{MHC}._try_aiter_mhc_post", f"{FUSED_MHC}.try_aiter_fused_mhc_post_pre"],
)
def test_each_route_is_declared_for_the_sglang_releases_whose_function_it_was_read_against(target):
    """sglang 0.5.23 and 1.0.0 have the same three functions: same parameters, same calls to aiter."""
    (versions,) = (declared.versions for declared in hook.routes() if declared.target == target)
    assert versions == ("0.5.23", "1.0.0")


class SglangBoundary:
    """The layer's own hc_ffn_post_pre: records its calls."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def layer():
    """A GLM-5.3-Flash decoder layer, as far as its boundary reads it."""
    return SimpleNamespace(
        config=SimpleNamespace(hc_mult=4, rms_norm_eps=1e-5, hc_eps=2e-6, hc_sinkhorn_iters=20),
        hc_ffn_fn=torch.zeros(24, 4 * H),
        hc_ffn_scale=torch.ones(3),
        hc_ffn_base=torch.zeros(24),
    )


def boundary_call(tokens, **changes):
    """The layer's call of its boundary: the streams as (tokens, 4 * hidden), the mixes flat."""
    arguments = {
        "hidden_states": torch.zeros(tokens, H, dtype=torch.bfloat16),
        "residual": torch.zeros(tokens, 4 * H, dtype=torch.bfloat16),
        "h_res": torch.ones(tokens, 16),
        "h_post": torch.ones(tokens, 4),
        "out_norm_weight": torch.ones(H, dtype=torch.bfloat16),
        "out_norm_eps": 4e-5,
    }
    return {**arguments, **changes}


def test_above_sglangs_cut_the_boundary_is_aklrs_fused_op_returned_in_the_layers_order(monkeypatch):
    tokens = SGLANG_CUT + 1
    next_post_mix = torch.ones(tokens, 4, 1)
    next_comb_mix = torch.ones(tokens, 4, 4)
    next_residual = torch.zeros(tokens, 4, H, dtype=torch.bfloat16)
    served = op(
        monkeypatch, "mhc_fused_post_pre", (next_post_mix, next_comb_mix, "layer input", next_residual)
    )
    sglangs, this_layer, arguments = SglangBoundary("never returned"), layer(), boundary_call(tokens)
    layer_input, streams, comb, post, norm_fused = BOUNDARY(sglangs, this_layer, **arguments)
    assert sglangs.calls == []
    assert (layer_input, norm_fused) == ("layer input", True)
    # the layer's shapes over the op's buffers: streams (tokens, 4 * hidden), mixes flat
    assert streams.shape == (tokens, 4 * H) and streams.data_ptr() == next_residual.data_ptr()
    assert comb.shape == (tokens, 16) and comb.data_ptr() == next_comb_mix.data_ptr()
    assert post.shape == (tokens, 4) and post.data_ptr() == next_post_mix.data_ptr()
    ((args, kwargs),) = served.calls
    x, residual, post_mix, comb_mix, fn, scale, base = args
    assert x is arguments["hidden_states"]
    assert residual.shape == (tokens, 4, H) and residual.data_ptr() == arguments["residual"].data_ptr()
    assert post_mix.shape == (tokens, 4) and post_mix.data_ptr() == arguments["h_post"].data_ptr()
    assert comb_mix.shape == (tokens, 4, 4) and comb_mix.data_ptr() == arguments["h_res"].data_ptr()
    assert (fn, scale, base) == (this_layer.hc_ffn_fn, this_layer.hc_ffn_scale, this_layer.hc_ffn_base)
    assert kwargs.pop("norm_weight") is arguments["out_norm_weight"]
    assert kwargs == {
        "rms_eps": 1e-5,
        "pre_eps": 2e-6,
        "sinkhorn_eps": 2e-6,
        # sglang's _MHC_POST_MULT_VALUE, which its separate post and pre run with
        "post_multiplier": 2.0,
        "sinkhorn_iters": 20,
        "norm_eps": 4e-5,
    }


@pytest.mark.parametrize("tokens", [1, SGLANG_CUT])
def test_up_to_sglangs_cut_the_boundary_is_sglangs_own_call(monkeypatch, tokens):
    served = op(monkeypatch, "mhc_fused_post_pre", "never returned")
    sglangs, this_layer, arguments = SglangBoundary("sglang's boundary"), layer(), boundary_call(tokens)
    assert BOUNDARY(sglangs, this_layer, **arguments) == "sglang's boundary"
    ((args, kwargs),) = sglangs.calls
    assert args == (this_layer,) and kwargs.keys() == arguments.keys()
    assert all(kwargs[name] is arguments[name] for name in arguments)
    assert served.calls == []


@pytest.mark.parametrize(
    "changes",
    [{}, {"hidden_states": rows_of_a_wider_buffer(SGLANG_CUT + 1, H)}],
    ids=["a Point the op does not serve", "memory the kernels do not read"],
)
def test_above_sglangs_cut_what_aklr_declines_runs_as_sglangs_separate_post_and_pre(monkeypatch, changes):
    """None is the layer's answer for a boundary it does not fuse: its caller then runs hc_post and hc_pre."""
    op(monkeypatch, "mhc_fused_post_pre", FallbackReason.NO_WORKLOAD)
    sglangs = SglangBoundary("never returned")
    assert BOUNDARY(sglangs, layer(), **boundary_call(SGLANG_CUT + 1, **changes)) is None
    assert sglangs.calls == []


def test_the_boundary_route_is_a_step_around_sglang_1_0_0s_layer():
    """Read against sglang 1.0.0's glm5_next.py: the layer's cut, its post multiplier and its return order."""
    (declared,) = (declared for declared in hook.routes() if declared.target == BOUNDARY_TARGET)
    assert declared.versions == ("1.0.0",) and declared.around
