# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's own call sites of aiter's mHC ops, served by AKLR's ``mhc_pre``, ``mhc_post`` and
``mhc_fused_post_pre``.

sglang's mHC pre and post (``kernels/ops/layernorm/mhc.py``: ``hc_pre`` and ``hc_post``, which GLM-5.3-Flash's
and DeepSeek-V4's layers call) reach aiter's ``mhc_pre`` and ``mhc_post`` through ``_try_aiter_mhc_pre`` and
``_try_aiter_mhc_post``, and the post fused with the next pre across a sublayer boundary
(``deepseek_v4_fused_mhc.py``) reaches aiter's ``mhc_fused_post_pre`` through ``try_aiter_fused_mhc_post_pre``.
With aiter's plugin interface AKLR serves those ops as a provider (``aklr.plugins.aiter.provider.mhc``); the
aiter of sglang's ROCm images has no such interface, so the calls never reach AKLR there. These routes take the
calls at sglang's functions instead, under the conditions of the provider's selectors: what an op does not serve
stays aiter's, which sglang's function then calls as before.

GLM-5.3-Flash's layer (``glm5_next.py``) fuses its attention post with its FFN pre only up to 16 tokens, the range
sglang measured aiter's fused kernel ahead of the separate post and pre; above it the layer answers ``None`` and its
caller runs ``hc_post`` and ``hc_pre``. A route around the layer's boundary asks ``mhc_fused_post_pre`` there: a
Point the op serves is one launch chain in place of the two ops, and one it declines stays the layer's ``None``.

Nothing here reads a tensor's values or waits for the GPU: the calls run inside sglang's CUDA graph captures."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.mhc.api import mhc_fused_post_pre, mhc_post, mhc_pre
from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

# aiter's default, which its ops run with when sglang passes no norm weight (nothing reads it then)
_AITER_NORM_EPS = 1e-6

# sglang 1.0.0's glm5_next.py: the tokens up to which its layer fuses the boundary itself
# (_MHC_FUSED_BOUNDARY_MAX_TOKENS), and the post multiplier of its mHC pre (_MHC_POST_MULT_VALUE)
_GLM5_NEXT_FUSED_BOUNDARY_MAX_TOKENS = 16
_GLM5_NEXT_POST_MULTIPLIER = 2.0


def _norm_eps(norm_weight, norm_eps, rms_eps):
    """The norm eps aiter would run with: sglang passes one only beside a norm weight, the streams' rms eps
    where the norm has none."""
    if norm_weight is None:
        return _AITER_NORM_EPS
    return rms_eps if norm_eps is None else norm_eps


@sglang_route("sglang.kernels.ops.layernorm.mhc._try_aiter_mhc_pre", versions=("0.5.23", "1.0.0"))
def _try_aiter_mhc_pre(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight,
    norm_eps,
):
    """sglang's aiter mHC pre as one ``mhc_pre`` call: (post_mix, comb_mix, layer_input), aiter's order and
    shapes, which sglang's ``hc_pre`` reshapes."""
    # the kernels read the streams as one row-major buffer
    if not residual.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    return mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        pre_eps=hc_pre_eps,
        sinkhorn_eps=hc_sinkhorn_eps,
        post_multiplier=hc_post_mult_value,
        sinkhorn_iters=sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=_norm_eps(norm_weight, norm_eps, rms_eps),
    )


@sglang_route("sglang.kernels.ops.layernorm.mhc._try_aiter_mhc_post", versions=("0.5.23", "1.0.0"))
def _try_aiter_mhc_post(x, residual, post_layer_mix, comb_res_mix):
    """sglang's aiter mHC post as one ``mhc_post`` call into new streams the op allocates as ``residual``
    holds them, where sglang's function allocates them itself."""
    if not (
        x.is_contiguous()
        and residual.is_contiguous()
        and post_layer_mix.is_contiguous()
        and comb_res_mix.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return mhc_post(x, residual, post_layer_mix, comb_res_mix)


@sglang_route(
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc.try_aiter_fused_mhc_post_pre",
    versions=("0.5.23", "1.0.0"),
)
def _try_aiter_fused_mhc_post_pre(
    layer_input,
    residual,
    post,
    comb,
    hc_fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_eps,
    hc_post_mult,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    """sglang's aiter fused mHC post + pre as one ``mhc_fused_post_pre`` call, returned in sglang's order:
    (next_residual, layer_input, post_mix as (tokens, 4), comb_mix, whether the norm was applied)."""
    # AKLR's post mix is (tokens, 4); aiter also takes (tokens, 4, 1)
    if post.dim() == 3 and post.shape[-1] == 1:
        post = post.squeeze(-1)
    if not (
        post.dim() == 2
        and layer_input.is_contiguous()
        and residual.is_contiguous()
        and post.is_contiguous()
        and comb.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = mhc_fused_post_pre(
        layer_input,
        residual,
        post,
        comb,
        hc_fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        pre_eps=hc_eps,
        sinkhorn_eps=hc_eps,
        post_multiplier=hc_post_mult,
        sinkhorn_iters=sinkhorn_iters,
        norm_weight=norm_weight,
        norm_eps=_norm_eps(norm_weight, norm_eps, rms_eps),
    )
    if isinstance(out, FallbackReason):
        return out
    next_post_mix, next_comb_mix, layer_input_out, next_residual = out
    return next_residual, layer_input_out, next_post_mix.squeeze(-1), next_comb_mix, norm_weight is not None


@sglang_route(
    "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.hc_ffn_post_pre", versions=("1.0.0",), around=True
)
def _glm5_next_hc_ffn_post_pre(
    orig, self, hidden_states, residual, h_res, h_post, out_norm_weight, out_norm_eps
):
    """GLM-5.3-Flash's fused attention post + FFN pre above the tokens sglang fuses itself: one
    ``mhc_fused_post_pre`` call, returned as the layer returns its own, (layer_input, streams as (tokens,
    4 * hidden), comb mix as (tokens, 16), post mix as (tokens, 4), whether the norm was applied). ``None``, the
    layer's answer for a boundary it does not fuse, where the op declines: the layer's caller then runs the
    separate post and pre. Up to sglang's cut the layer's own code runs."""
    tokens, hidden = hidden_states.shape
    if tokens <= _GLM5_NEXT_FUSED_BOUNDARY_MAX_TOKENS:
        return orig(
            self,
            hidden_states=hidden_states,
            residual=residual,
            h_res=h_res,
            h_post=h_post,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
        )
    config = self.config
    streams = config.hc_mult
    fused = _try_aiter_fused_mhc_post_pre(
        hidden_states,
        residual.view(tokens, streams, hidden),
        h_post.view(tokens, streams),
        h_res.view(tokens, streams, streams),
        self.hc_ffn_fn,
        self.hc_ffn_scale,
        self.hc_ffn_base,
        config.rms_norm_eps,
        config.hc_eps,
        _GLM5_NEXT_POST_MULTIPLIER,
        config.hc_sinkhorn_iters,
        out_norm_weight,
        out_norm_eps,
    )
    if isinstance(fused, FallbackReason):
        return None
    next_residual, layer_input, post, comb, norm_fused = fused
    return (
        layer_input,
        next_residual.reshape(tokens, -1),
        comb.reshape(tokens, streams * streams),
        post.reshape(tokens, streams),
        norm_fused,
    )
