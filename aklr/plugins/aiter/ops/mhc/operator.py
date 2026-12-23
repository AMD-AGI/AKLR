# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.mhc.baseline import MhcFusedPostPreBaseline, MhcPostBaseline, MhcPreBaseline
from aklr.plugins.aiter.ops.mhc.initializer import MhcInitializer
from aklr.plugins.aiter.ops.mhc.reference import MhcFusedPostPreReference, MhcPostReference, MhcPreReference

n_tokens = Axis(name="n_tokens", description="tokens")
hidden_size = Axis(name="hidden_size", description="columns per stream")
streams = Axis(name="streams", description="four residual streams")
projection_size = Axis(name="projection_size", description="four times hidden_size")
mixes = Axis(name="mixes", description="4 pre logits, plus 4 post and 16 combination logits outside hc_head")
scale_groups = Axis(name="scale_groups", description="three logit scales; pre-only calls use just the first")
one = Axis(name="one", description="trailing singleton of the post mix")

_BF16 = (torch.bfloat16,)
_FP32 = (torch.float32,)
_LAYER_SHAPE = (n_tokens, hidden_size)
_RESIDUAL_SHAPE = (n_tokens, streams, hidden_size)


class _MhcPostDefinition(Definition):
    """Bind post with a three-dimensional mix and a two-dimensional x, preserving all scalars."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        mix = call["post_layer_mix"]
        if isinstance(mix, torch.Tensor) and mix.ndim == 2:
            # aiter also accepts (M, 4), but post workloads use mhc_pre's (M, 4, 1) output shape.
            call["post_layer_mix"] = mix.unsqueeze(-1)
        x = call["x"]
        if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[1] == 1:
            # aiter reads (M, 1, H) as one row per token, just like the (M, H) in post workloads.
            call["x"] = x.squeeze(1)
        return call


class _FusedMhcDefinition(Definition):
    """Bind fused post-pre with a two-dimensional post mix, preserving all scalars."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        mix = call["post_layer_mix"]
        if isinstance(mix, torch.Tensor) and mix.ndim == 3 and mix.shape[-1] == 1:
            # Fused workloads use (M, 4) even when the mix comes directly from mhc_pre as (M, 4, 1).
            call["post_layer_mix"] = mix.squeeze(-1)
        return call


@aiter_op(target="mhc_pre", op_version=1, version=">=0.1.30", path="aiter/ops/mhc.py")
class MhcPre(Operator):
    """Project four residual streams into mixes and the next layer input."""

    name = "aiter.mhc_pre@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description="Compute the pre and post gates, Sinkhorn combination mix and folded layer input.",
        inputs={
            "residual": Tensor(shape=_RESIDUAL_SHAPE, dtypes=_BF16, description="residual streams"),
            "fn": Tensor(
                shape=(mixes, projection_size),
                dtypes=(torch.float32, torch.int32),
                description="FP32 projection or block-interleaved BF16 hi/lo pairs",
            ),
            "hc_scale": Tensor(shape=(scale_groups,), dtypes=_FP32, description="scale of each logit group"),
            "hc_base": Tensor(shape=(mixes,), dtypes=_FP32, description="bias per logit"),
            "rms_eps": Scalar(
                type=float,
                description="added to the mean square of the flat streams",
                optional=True,
                default=1e-6,
            ),
            "hc_pre_eps": Scalar(
                type=float, description="added to the sigmoid of each pre logit", optional=True, default=1e-6
            ),
            "hc_sinkhorn_eps": Scalar(
                type=float, description="added in each Sinkhorn normalization", optional=True, default=1e-6
            ),
            "hc_post_mult_value": Scalar(
                type=float, description="post mix multiplier", optional=True, default=1.0
            ),
            "sinkhorn_repeat": Scalar(
                type=int, description="Sinkhorn iterations; zero for hc_head", optional=True, default=20
            ),
            "norm_weight": Tensor(
                shape=(hidden_size,), dtypes=_BF16, description="final RMSNorm scale", optional=True
            ),
            "norm_eps": Scalar(
                type=float,
                description="added to the mean square of the next layer input",
                optional=True,
                default=1e-6,
            ),
            "large_m_splitk": Scalar(
                type=bool, description="aiter split-K schedule", optional=True, default=False
            ),
            "w_preshuffle_bf16": Scalar(
                type=int, values=(0, 1), description="fn packed by mhc_shuffle_fn", optional=True, default=0
            ),
            "res_preshuffle": Scalar(
                type=bool,
                description="use aiter's shuffled residual layout when active",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "post_mix": Tensor(
                shape=(n_tokens, streams, one), dtypes=_FP32, description="next post mix", mutable=True
            ),
            "comb_mix": Tensor(
                shape=(n_tokens, streams, streams),
                dtypes=_FP32,
                description="next combination mix",
                mutable=True,
            ),
            "layer_input": Tensor(
                shape=_LAYER_SHAPE, dtypes=_BF16, description="next layer input", mutable=True
            ),
        },
    )
    reference = MhcPreReference
    baseline = MhcPreBaseline
    initializer = MhcInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        residual = call["residual"]
        repeat = call["sinkhorn_repeat"]
        fn = call["fn"]
        scales = call["hc_scale"].numel()
        return (
            residual.shape[1] == 4
            and (fn.shape[0] == 24 or (repeat == 0 and fn.shape[0] == 4))
            and fn.shape[1] == 4 * residual.shape[-1]
            and fn.dtype == (torch.int32 if call["w_preshuffle_bf16"] else torch.float32)
            and repeat is not None
            and (scales > 0 if repeat <= 0 else scales == 3)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        tokens, count, width = call["residual"].shape
        return {
            "post_mix": torch.empty((tokens, count, 1), device="meta", dtype=torch.float32),
            "comb_mix": torch.empty((tokens, count, count), device="meta", dtype=torch.float32),
            "layer_input": torch.empty((tokens, width), device="meta", dtype=torch.bfloat16),
        }


@aiter_op(target="mhc_post", op_version=1, version=">=0.1.30", path="aiter/ops/mhc.py")
class MhcPost(Operator):
    """Write the mixed residual streams into the caller's output buffer."""

    name = "aiter.mhc_post@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _MhcPostDefinition(
        description="Combine the layer output and residual streams into out.",
        inputs={
            "out": Tensor(
                shape=_RESIDUAL_SHAPE, dtypes=_BF16, description="new residual streams", mutable=True
            ),
            "x": Tensor(shape=_LAYER_SHAPE, dtypes=_BF16, description="layer output"),
            "residual": Tensor(shape=_RESIDUAL_SHAPE, dtypes=_BF16, description="residual streams"),
            "post_layer_mix": Tensor(
                shape=(n_tokens, streams, one), dtypes=_FP32, description="layer weights"
            ),
            "comb_res_mix": Tensor(
                shape=(n_tokens, streams, streams), dtypes=_FP32, description="stream weights"
            ),
            "store_nt": Scalar(type=int, description="aiter store policy", optional=True, default=-1),
            "res_preshuffle": Scalar(
                type=bool,
                description="use aiter's shuffled residual layout when active",
                optional=True,
                default=False,
            ),
        },
        outputs={},
    )
    reference = MhcPostReference
    baseline = MhcPostBaseline
    initializer = MhcInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return (
            super().supports(call)
            and call["residual"].shape[1] == 4
            and call["post_layer_mix"].shape[-1] == 1
            and call["out"].is_contiguous()
        )


@aiter_op(target="mhc_fused_post_pre", op_version=1, version=">=0.1.30", path="aiter/ops/mhc.py")
class MhcFusedPostPre(Operator):
    """Fuse post and the next pre on the BF16-rounded streams."""

    name = "aiter.mhc_fused_post_pre@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _FusedMhcDefinition(
        description="Update the streams, compute the next mixes and optionally normalize the layer input.",
        inputs={
            "layer_input": Tensor(shape=_LAYER_SHAPE, dtypes=_BF16, description="layer output"),
            "residual_in": Tensor(shape=_RESIDUAL_SHAPE, dtypes=_BF16, description="residual streams"),
            "post_layer_mix": Tensor(shape=(n_tokens, streams), dtypes=_FP32, description="layer weights"),
            "comb_res_mix": Tensor(
                shape=(n_tokens, streams, streams), dtypes=_FP32, description="stream weights"
            ),
            "fn": Tensor(
                shape=(mixes, projection_size),
                dtypes=(torch.float32, torch.int32),
                description="FP32 projection or block-interleaved BF16 hi/lo pairs",
            ),
            "hc_scale": Tensor(shape=(scale_groups,), dtypes=_FP32, description="scale of each logit group"),
            "hc_base": Tensor(shape=(mixes,), dtypes=_FP32, description="bias per logit"),
            "rms_eps": Scalar(
                type=float,
                description="added to the mean square of the flat streams",
                optional=True,
                default=1e-6,
            ),
            "hc_pre_eps": Scalar(
                type=float, description="added to the sigmoid of each pre logit", optional=True, default=1e-6
            ),
            "hc_sinkhorn_eps": Scalar(
                type=float, description="added in each Sinkhorn normalization", optional=True, default=1e-6
            ),
            "hc_post_mult_value": Scalar(
                type=float, description="post mix multiplier", optional=True, default=1.0
            ),
            "sinkhorn_repeat": Scalar(
                type=int, description="Sinkhorn iterations; zero for hc_head", optional=True, default=20
            ),
            "norm_weight": Tensor(
                shape=(hidden_size,), dtypes=_BF16, description="final RMSNorm scale", optional=True
            ),
            "norm_eps": Scalar(
                type=float,
                description="added to the mean square of the next layer input",
                optional=True,
                default=1e-6,
            ),
            "w_preshuffle_bf16": Scalar(
                type=bool,
                description="fn packed by mhc_shuffle_fn",
                optional=True,
                default=False,
            ),
            "res_preshuffle": Scalar(
                type=bool,
                description="use aiter's shuffled residual layout when active",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "next_post_mix": Tensor(
                shape=(n_tokens, streams, one), dtypes=_FP32, description="next post mix", mutable=True
            ),
            "next_comb_mix": Tensor(
                shape=(n_tokens, streams, streams),
                dtypes=_FP32,
                description="next combination mix",
                mutable=True,
            ),
            "layer_input_out": Tensor(
                shape=_LAYER_SHAPE, dtypes=_BF16, description="next layer input", mutable=True
            ),
            "next_residual": Tensor(
                shape=_RESIDUAL_SHAPE, dtypes=_BF16, description="new residual streams", mutable=True
            ),
        },
    )
    reference = MhcFusedPostPreReference
    baseline = MhcFusedPostPreBaseline
    initializer = MhcInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        residual = call["residual_in"]
        repeat = call["sinkhorn_repeat"]
        fn = call["fn"]
        scales = call["hc_scale"].numel()
        return (
            residual.shape[1] == 4
            and (fn.shape[0] == 24 or (repeat == 0 and fn.shape[0] == 4))
            and fn.shape[1] == 4 * residual.shape[-1]
            and fn.dtype == (torch.int32 if call["w_preshuffle_bf16"] else torch.float32)
            and repeat is not None
            and (scales > 0 if repeat <= 0 else scales == 3)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        residual = call["residual_in"]
        tokens, count, width = residual.shape
        return {
            "next_post_mix": torch.empty((tokens, count, 1), device="meta", dtype=torch.float32),
            "next_comb_mix": torch.empty((tokens, count, count), device="meta", dtype=torch.float32),
            "layer_input_out": torch.empty((tokens, width), device="meta", dtype=torch.bfloat16),
            "next_residual": torch.empty_like(residual, device="meta"),
        }
