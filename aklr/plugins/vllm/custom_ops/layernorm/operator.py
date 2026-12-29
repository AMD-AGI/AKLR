# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.layernorm.baseline import (
    GemmaRMSNormBaseline,
    LayerNormBaseline,
    RMSNormBaseline,
    RMSNormGatedBaseline,
)
from aklr.plugins.vllm.custom_ops.layernorm.initializer import GemmaRMSNormInitializer, RMSNormInitializer
from aklr.plugins.vllm.custom_ops.layernorm.reference import (
    GemmaRMSNormReference,
    LayerNormReference,
    RMSNormGatedReference,
    RMSNormReference,
)

m = Axis(name="m", description="tokens")
hidden = Axis(name="hidden", description="the normalized size")
heads = Axis(name="heads", description="heads, each normalized apart")


def _norm_outputs(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    outputs = {"out": torch.empty_like(call["x"], device="meta")}
    if call["residual"] is not None:
        outputs["residual_out"] = torch.empty_like(call["x"], device="meta")
    return outputs


class RMSNorm(Operator):
    """vLLM's RMSNorm, with or without its fused residual add."""

    name = "vllm.rms_norm@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward_native of vLLM's RMSNorm on a row a token. Without residual, out normalizes x."
            " With residual, residual_out = x + residual and out normalizes it. The mean square is over"
            " the first variance_size_override columns when given. A kernel leaves x and residual unchanged;"
            " vLLM's own residual path may write them and return them"
        ),
        inputs={
            "x": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the hidden states",
            ),
            "residual": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the residual stream added before the norm; None for a norm alone",
                optional=True,
            ),
            "weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's weight; ones when the layer has none",
            ),
            "variance_epsilon": Scalar(type=float, description="the layer's variance_epsilon"),
            "variance_size_override": Scalar(
                type=int,
                description="the layer's variance_size_override: the columns the mean square is over",
                optional=True,
            ),
            "pass_weight": Scalar(
                type=bool, description="the layer's pass_weight: whether a call without residual uses weight"
            ),
            "pass_weight_add": Scalar(
                type=bool,
                description="the layer's pass_weight_add: whether a call with residual uses weight",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the normalized rows",
                mutable=True,
            ),
            "residual_out": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="x + residual in x's dtype; None without residual",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = RMSNormReference
    baseline = RMSNormBaseline
    initializer = RMSNormInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Normalized rows and the optional residual sum, both in x's dtype."""
        return _norm_outputs(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, residual of x's dtype and variance_size_override None or 1 to all of x's columns."""
        if not super().supports(call):
            return False
        x, residual, variance_size = call["x"], call["residual"], call["variance_size_override"]
        return (residual is None or residual.dtype == x.dtype) and (
            variance_size is None or 1 <= variance_size <= x.shape[1]
        )


class GemmaRMSNorm(Operator):
    """vLLM's GemmaRMSNorm, with or without its fused residual add."""

    name = "vllm.gemma_rms_norm@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward_native of vLLM's GemmaRMSNorm on a row a token. Without residual, out normalizes x."
            " With residual, residual_out = x + residual and out normalizes it. The normalized rows are"
            " multiplied by 1 + weight in float32 before they return to x's dtype"
        ),
        inputs={
            "x": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the hidden states",
            ),
            "residual": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the residual stream added before the norm; None for a norm alone",
                optional=True,
            ),
            "weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's weight, w in 1 + w",
            ),
            "variance_epsilon": Scalar(type=float, description="the layer's variance_epsilon"),
        },
        outputs={
            "out": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the normalized rows",
                mutable=True,
            ),
            "residual_out": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="x + residual in x's dtype; None without residual",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = GemmaRMSNormReference
    baseline = GemmaRMSNormBaseline
    initializer = GemmaRMSNormInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Normalized rows and the optional residual sum, both in x's dtype."""
        return _norm_outputs(call)


class LayerNorm(Operator):
    """vLLM's mean-centered LayerNorm with a weight."""

    name = "vllm.layer_norm@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward_native of vLLM's LayerNorm on a row a token: normalize x over hidden, multiply"
            " by weight and add bias when given. It computes in the promoted dtype of x and weight, then"
            " returns x's dtype. A layer without weight is not taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the hidden states",
            ),
            "weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's weight",
            ),
            "eps": Scalar(type=float, description="the layer's eps"),
            "bias": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's bias; None without one",
                optional=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the normalized rows",
                mutable=True,
            ),
        },
    )

    reference = LayerNormReference
    baseline = LayerNormBaseline
    initializer = Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and weight has the computation's dtype, as does bias when given."""
        if not super().supports(call):
            return False
        weight_dtype = call["weight"].dtype
        bias = call["bias"]
        return torch.promote_types(call["x"].dtype, weight_dtype) == weight_dtype and (
            bias is None or bias.dtype == weight_dtype
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = call["x"]
        return {"out": torch.empty(x.shape, dtype=x.dtype, device="meta")}


class RMSNormGated(Operator):
    """vLLM's RMSNormGated on tokens and heads, with an optional activation gate."""

    name = "vllm.rms_norm_gated@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward of vLLM's RMSNormGated on x shaped tokens, heads, hidden, as Qwen GDN calls it:"
            " RMS-normalize hidden, or each group_size columns of it, then multiply by weight. With z,"
            " activation(z) multiplies after the norm when norm_before_gate, else before it"
        ),
        inputs={
            "x": Tensor(
                shape=(m, heads, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the attention output",
            ),
            "weight": Tensor(
                shape=(hidden,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's weight",
            ),
            "eps": Scalar(type=float, description="the layer's eps"),
            "norm_before_gate": Scalar(
                type=bool, description="the layer's norm_before_gate: whether z multiplies after the norm"
            ),
            "activation": Scalar(
                type=str,
                values=("swish", "silu", "sigmoid"),
                description="the layer's activation of z; swish is silu",
            ),
            "z": Tensor(
                shape=(m, heads, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate; None for no gate",
                optional=True,
            ),
            "group_size": Scalar(
                type=int,
                description="the layer's group_size: columns normalized together; None for all of hidden",
                optional=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, heads, hidden),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated normalized rows",
                mutable=True,
            ),
        },
    )

    reference = RMSNormGatedReference
    baseline = RMSNormGatedBaseline
    initializer = Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and group_size is None or a positive divisor of hidden."""
        if not super().supports(call):
            return False
        group_size = call["group_size"]
        return group_size is None or (group_size > 0 and call["x"].shape[2] % group_size == 0)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = call["x"]
        return {"out": torch.empty(x.shape, dtype=x.dtype, device="meta")}
