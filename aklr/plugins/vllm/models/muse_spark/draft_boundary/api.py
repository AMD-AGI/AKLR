# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.muse_spark.draft_boundary.contract import MUSE_SPARK_DRAFT_BOUNDARY

__all__ = ["muse_spark_draft_boundary"]


@api(MUSE_SPARK_DRAFT_BOUNDARY)
def muse_spark_draft_boundary(
    branch,
    stream,
    alpha,
    beta,
    pre_weight,
    post_weight=None,
    post_eps=1e-8,
    post_gain=0.0,
    pre_eps=1e-5,
    pre_gain=0.0,
    out=None,
): ...


@vllm_route(
    "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM.forward",
    # vLLM 0.35.0 moved Muse Spark's DSpark draft from models/muse_spark/common/dspark.py to amd/dspark.py, its
    # backbone's forward without the specialized draft (MuseSparkDSparkForCausalLM.forward asks its kernels first)
    "vllm.models.muse_spark.amd.dspark.MuseSparkDSparkModel.forward",
    versions=("0.35.0",),
)
def _forward(self, input_ids, positions, input_embeds=None):
    """The backbone of Muse Spark's DSpark draft, with vLLM's own sequence and each boundary between two
    sublayers as one op call. vLLM's layer runs, after its attention and again after its feed-forward, the
    branch's post-norm, the gated add into the float32 stream, the stream's cast to the draft's dtype and the
    next sublayer's input norm as calls of their own: seven launches a boundary, ten boundaries a step. The
    attention and the feed-forward are vLLM's modules, called as vLLM calls them, so their own routes stand.

    The draft is replicated on every TP rank and a boundary reads only this rank's rows, so a boundary the op
    declines is vLLM's own calls on this rank alone."""
    boundaries = _boundaries(self)
    if boundaries is None:
        return FallbackReason.OUT_OF_CONTRACT
    dtype = self.default_dtype
    hidden = self.embed_input_ids(input_ids) if input_embeds is None else input_embeds
    stream = hidden.to(self.config.residual_dtype)
    if stream is hidden:
        # the op writes the stream in place
        stream = stream.clone()
    layers = self.layers
    x = layers[0].self_attn.pre_qkv_proj_norm(stream.to(dtype), out_dtype=dtype)
    for layer, (after_attention, after_feed_forward) in zip(layers, boundaries):
        x, stream = _boundary(
            layer.self_attn(positions=positions, hidden_states=x), stream, after_attention, dtype
        )
        x, stream = _boundary(layer.feed_forward(x), stream, after_feed_forward, dtype)
    return x


def _boundary(branch, stream, b, dtype):
    """(the next sublayer's input, the stream) after the boundary ``b``: the op's, or vLLM's own calls."""
    out = muse_spark_draft_boundary(branch, stream, b.alpha, b.beta, b.pre_weight, **b.scalars)
    if not isinstance(out, FallbackReason):
        return out, stream
    stream = b.add(stream=stream, branch=b.post(branch))
    return b.pre(stream.to(dtype), **b.pre_kwargs), stream


def _boundaries(model) -> list[tuple[SimpleNamespace, SimpleNamespace]] | None:
    """Each layer's two boundaries as the op takes them, or None for a backbone whose boundaries the contract
    does not state: vLLM's forward then runs."""
    layers = model.layers
    if (
        # a draft that runs its backbone with kernels of its own
        getattr(model, "specialized_draft", None) is not None or len(layers) == 0
    ):
        return None
    dtype = model.default_dtype
    boundaries = []
    for index, layer in enumerate(layers):
        if index + 1 < len(layers):
            # vLLM's layer passes its input norm the dtype to store
            following, pre_kwargs = layers[index + 1].self_attn.pre_qkv_proj_norm, dict(out_dtype=dtype)
        else:
            following, pre_kwargs = model.norm, {}
        pair = (
            _stated(layer.post_attn_norm, layer.add_attn, layer.pre_ffn_norm, {}),
            _stated(layer.post_ffn_norm, layer.add_ffn, following, pre_kwargs),
        )
        if None in pair:
            return None
        boundaries.append(pair)
    return boundaries


def _stated(post, add, pre, pre_kwargs) -> SimpleNamespace | None:
    alpha, beta = getattr(add, "alpha", None), getattr(add, "beta", None)
    if (
        # the gate's coefficients, a value a channel, as vLLM materializes them after loading
        not getattr(add, "_coefficients_ready", False)
        or not isinstance(alpha, torch.Tensor)
        or not isinstance(beta, torch.Tensor)
        # a post-norm's weight scales the branch before the norm; an input norm's scales its output
        or (post.has_weight and not post.applies_weight_before_norm)
        or not pre.has_weight
        or pre.applies_weight_before_norm
        # the norms' variance is over the whole width
        or post.variance_size_override is not None
        or pre.variance_size_override is not None
    ):
        return None
    return SimpleNamespace(
        post=post,
        add=add,
        pre=pre,
        pre_kwargs=pre_kwargs,
        alpha=alpha,
        beta=beta,
        pre_weight=pre.weight,
        scalars=dict(
            post_weight=post.weight if post.has_weight else None,
            post_eps=post.variance_epsilon,
            post_gain=post.fused_gain_center,
            pre_eps=pre.variance_epsilon,
            pre_gain=pre.fused_gain_center,
        ),
    )
