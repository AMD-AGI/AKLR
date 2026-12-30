# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.mhc import baseline, initializer, reference

tokens = Axis(name="tokens", description="token rows")
streams = Axis(name="streams", description="parallel residual streams")
hidden = Axis(name="hidden", description="hidden size per stream")
width = Axis(name="width", description="streams times hidden")
one = Axis(name="one", description="singleton dimension")


class HCHead(Operator):
    """Collapse the residual streams of each token using learned sigmoid gates."""

    name = "vllm.hc_head@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="Project RMS-normalized flattened residuals to gates and reduce the original streams.",
        inputs={
            "hidden_states": Tensor(
                shape=(tokens, streams, hidden), dtypes=(torch.bfloat16,), description="residuals"
            ),
            "hc_fn": Tensor(shape=(streams, width), dtypes=(torch.float32,), description="gate projection"),
            "hc_scale": Tensor(shape=(one,), dtypes=(torch.float32,), description="shared logit scale"),
            "hc_base": Tensor(
                shape=(streams,), dtypes=(torch.float32,), description="per-stream gate biases"
            ),
            "rms_norm_eps": Scalar(type=float, description="RMS stabilization"),
            "hc_eps": Scalar(type=float, description="offset added to each sigmoid gate"),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="weighted sum", mutable=True
            ),
        },
    )
    reference = reference.HCHeadReference
    baseline = baseline.HCHeadBaseline
    initializer = initializer.HCHeadInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        residual = call["hidden_states"]
        return (
            residual.shape[1] == 4
            and call["hc_fn"].shape[1] == residual.shape[1] * residual.shape[2]
            and call["hc_scale"].numel() == 1
        )


class MHCPost(Operator):
    """Mix the sublayer output into the residual streams for the next block."""

    name = "vllm.mhc_post@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="Mix the residuals with the transposed stream matrix and add the gated sublayer output.",
        inputs={
            "x": Tensor(shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="sublayer output"),
            "residual": Tensor(
                shape=(tokens, streams, hidden), dtypes=(torch.bfloat16,), description="residual streams"
            ),
            "post_layer_mix": Tensor(
                shape=(tokens, streams, one), dtypes=(torch.float32,), description="sublayer gates"
            ),
            "comb_res_mix": Tensor(
                shape=(tokens, streams, streams),
                dtypes=(torch.float32,),
                description="input to output mixing",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, streams, hidden),
                dtypes=(torch.bfloat16,),
                description="updated streams",
                mutable=True,
            ),
        },
    )
    reference = reference.MHCPostReference
    baseline = baseline.MHCPostBaseline
    initializer = initializer.MHCPostInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return super().supports(call) and call["post_layer_mix"].shape[1:] == (4, 1)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The residual's shape and dtype, also of a call left to vLLM, as one in fp16 is."""
        return {"out": torch.empty_like(call["residual"], device="meta")}


mixes = Axis(name="mixes", description="pre, post and stream matrix logits")
scales = Axis(name="scales", description="one scale per logit group")


def _projection_supported(call: dict[str, Any]) -> bool:
    count, size = call["residual"].shape[1:]
    return (
        count == 4
        and call["fn"].shape == (count * (count + 2), count * size)
        and call["hc_scale"].numel() == 3
        and call["sinkhorn_repeat"] > 0
    )


class MHCPre(Operator):
    """Compute the mixing coefficients and input of a DeepSeek sublayer."""

    name = "vllm.mhc_pre@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="Project residuals, normalize mixing weights with Sinkhorn and collapse the streams.",
        inputs={
            "residual": Tensor(
                shape=(tokens, streams, hidden), dtypes=(torch.bfloat16,), description="residual streams"
            ),
            "fn": Tensor(shape=(mixes, width), dtypes=(torch.float32,), description="mixing projection"),
            "hc_scale": Tensor(
                shape=(scales,), dtypes=(torch.float32,), description="pre, post and matrix scales"
            ),
            "hc_base": Tensor(shape=(mixes,), dtypes=(torch.float32,), description="logit offsets"),
            "rms_eps": Scalar(type=float, description="projection RMS stabilization"),
            "hc_pre_eps": Scalar(type=float, description="pre gate floor"),
            "hc_sinkhorn_eps": Scalar(type=float, description="Sinkhorn stabilization"),
            "hc_post_mult_value": Scalar(type=float, description="post gate multiplier"),
            "sinkhorn_repeat": Scalar(type=int, description="number of row and column normalizations"),
            "n_splits": Scalar(type=int, optional=True, default=1, description="split-K factor"),
            "norm_weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16,),
                optional=True,
                description="optional RMSNorm weight",
            ),
            "norm_eps": Scalar(
                type=float, optional=True, default=0.0, description="final RMSNorm stabilization"
            ),
        },
        outputs={
            "post_mix": Tensor(
                shape=(tokens, streams, one), dtypes=(torch.float32,), description="post gates", mutable=True
            ),
            "comb_mix": Tensor(
                shape=(tokens, streams, streams),
                dtypes=(torch.float32,),
                description="residual mixing",
                mutable=True,
            ),
            "layer_input": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                description="collapsed streams",
                mutable=True,
            ),
        },
    )
    reference = reference.MHCPreReference
    baseline = baseline.MHCPreBaseline
    initializer = initializer.MHCPreInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return super().supports(call) and _projection_supported(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, count, size = call["residual"].shape
        return {
            "post_mix": torch.empty(rows, count, 1, device="meta", dtype=torch.float32),
            "comb_mix": torch.empty(rows, count, count, device="meta", dtype=torch.float32),
            "layer_input": torch.empty(rows, size, device="meta", dtype=torch.bfloat16),
        }


class MHCFusedPostPre(Operator):
    """Update the residual streams and compute the next sublayer's mixing in one call."""

    name = "vllm.mhc_fused_post_pre@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="Apply post mixing before the following projection, gate computation and collapse.",
        inputs={
            "x": Tensor(shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="sublayer output"),
            "residual": Tensor(
                shape=(tokens, streams, hidden), dtypes=(torch.bfloat16,), description="residual streams"
            ),
            "post_layer_mix": Tensor(
                shape=(tokens, streams, one), dtypes=(torch.float32,), description="sublayer gates"
            ),
            "comb_res_mix": Tensor(
                shape=(tokens, streams, streams),
                dtypes=(torch.float32,),
                description="input to output mixing",
            ),
            "fn": Tensor(shape=(mixes, width), dtypes=(torch.float32,), description="mixing projection"),
            "hc_scale": Tensor(
                shape=(scales,), dtypes=(torch.float32,), description="pre, post and matrix scales"
            ),
            "hc_base": Tensor(shape=(mixes,), dtypes=(torch.float32,), description="logit offsets"),
            "rms_eps": Scalar(type=float, description="projection RMS stabilization"),
            "hc_pre_eps": Scalar(type=float, description="pre gate floor"),
            "hc_sinkhorn_eps": Scalar(type=float, description="Sinkhorn stabilization"),
            "hc_post_mult_value": Scalar(type=float, description="post gate multiplier"),
            "sinkhorn_repeat": Scalar(type=int, description="number of row and column normalizations"),
            "n_splits": Scalar(type=int, optional=True, default=1, description="split-K factor"),
            "tile_n": Scalar(type=int, optional=True, default=1, description="projection tile width"),
            "norm_weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16,),
                optional=True,
                description="optional RMSNorm weight",
            ),
            "norm_eps": Scalar(
                type=float, optional=True, default=0.0, description="final RMSNorm stabilization"
            ),
        },
        outputs={
            "updated": Tensor(
                shape=(tokens, streams, hidden),
                dtypes=(torch.bfloat16,),
                description="updated streams",
                mutable=True,
            ),
            "post_mix": Tensor(
                shape=(tokens, streams, one), dtypes=(torch.float32,), description="post gates", mutable=True
            ),
            "comb_mix": Tensor(
                shape=(tokens, streams, streams),
                dtypes=(torch.float32,),
                description="residual mixing",
                mutable=True,
            ),
            "layer_input": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                description="collapsed streams",
                mutable=True,
            ),
        },
    )
    reference = reference.MHCFusedPostPreReference
    baseline = baseline.MHCFusedPostPreBaseline
    initializer = initializer.MHCFusedPostPreInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return (
            super().supports(call) and _projection_supported(call) and call["post_layer_mix"].shape[-1] == 1
        )


class MHCPreDelayed(Operator):
    """DeepSeek V4.1's delayed gate projection with a preceding post update."""

    name = "vllm.mhc_pre_delayed@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="Update streams, collapse with carried gates and compute gates for the next sublayer.",
        inputs={
            "residual": Tensor(
                shape=(tokens, streams, hidden), dtypes=(torch.bfloat16,), description="residual streams"
            ),
            "fn": Tensor(shape=(mixes, width), dtypes=(torch.float32,), description="mixing projection"),
            "hc_scale": Tensor(
                shape=(scales,), dtypes=(torch.float32,), description="pre, post and matrix scales"
            ),
            "hc_base": Tensor(shape=(mixes,), dtypes=(torch.float32,), description="logit offsets"),
            "rms_eps": Scalar(type=float, description="projection RMS stabilization"),
            "hc_pre_eps": Scalar(type=float, description="pre gate floor"),
            "hc_sinkhorn_eps": Scalar(type=float, description="Sinkhorn stabilization"),
            "hc_post_mult_value": Scalar(type=float, description="post gate multiplier"),
            "sinkhorn_repeat": Scalar(type=int, description="number of row and column normalizations"),
            "pre_mix": Tensor(
                shape=(tokens, streams), dtypes=(torch.float32,), optional=True, description="carried gates"
            ),
            "x": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                optional=True,
                description="native entry projection",
            ),
            "norm_weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16,),
                optional=True,
                description="optional RMSNorm weight",
            ),
            "norm_eps": Scalar(type=float, optional=True, default=1e-6, description="RMS stabilization"),
            "sublayer_out": Tensor(
                shape=(tokens, hidden), dtypes=(torch.bfloat16,), optional=True, description="previous output"
            ),
            "post_layer_mix": Tensor(
                shape=(tokens, streams, one), dtypes=(torch.float32,), optional=True, description="post gates"
            ),
            "comb_res_mix": Tensor(
                shape=(tokens, streams, streams),
                dtypes=(torch.float32,),
                optional=True,
                description="stream matrix",
            ),
            "fn_packed": Tensor(
                shape=(mixes, width),
                dtypes=(torch.float32,),
                optional=True,
                description="native packed projection",
            ),
        },
        outputs={
            "updated": Tensor(
                shape=(tokens, streams, hidden),
                dtypes=(torch.bfloat16,),
                description="updated streams",
                mutable=True,
            ),
            "post_mix": Tensor(
                shape=(tokens, streams, one), dtypes=(torch.float32,), description="post gates", mutable=True
            ),
            "comb_mix": Tensor(
                shape=(tokens, streams, streams),
                dtypes=(torch.float32,),
                description="residual mixing",
                mutable=True,
            ),
            "layer_input": Tensor(
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                description="collapsed streams",
                mutable=True,
            ),
            "next_pre": Tensor(
                shape=(tokens, streams), dtypes=(torch.float32,), mutable=True, description="new gates"
            ),
        },
    )
    reference = reference.MHCPreDelayedReference
    baseline = baseline.MHCPreDelayedBaseline
    initializer = initializer.MHCFusedPostPreInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return (
            super().supports(call)
            and _projection_supported(call)
            and call["x"] is None
            and call["fn_packed"] is None
            and call["pre_mix"] is not None
            and call["sublayer_out"] is not None
            and call["comb_res_mix"] is not None
            and call["post_layer_mix"] is not None
            and call["post_layer_mix"].shape[-1] == 1
        )
