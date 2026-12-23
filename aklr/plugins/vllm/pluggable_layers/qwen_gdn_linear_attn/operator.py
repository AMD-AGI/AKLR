# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.qwen_gdn_linear_attn.baseline import GDNOutputProjectionBaseline
from aklr.plugins.vllm.pluggable_layers.qwen_gdn_linear_attn.initializer import (
    GDNOutputProjectionInitializer,
)
from aklr.plugins.vllm.pluggable_layers.qwen_gdn_linear_attn.reference import GDNOutputProjectionReference

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens")
heads = Axis(name="heads", description="value heads on this GPU")
d = Axis(name="d", description="the value head dim, head_v_dim")
k = Axis(name="k", description="out_proj's input size on this GPU: heads times d")
h = Axis(name="h", description="hidden size")


class GDNOutputProjection(Operator):
    """The output projection of a gated delta net layer on one GPU of a server without tensor parallelism:
    _output_projection of vLLM's QwenGatedDeltaNetAttention, which OlmoHybridGatedDeltaNetAttention
    inherits, from the core attention's output and its gate to the layer's output.
    """

    name = "vllm.gdn_output_projection@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = out_proj(norm(core_attn_out, z).flatten(-2)): QwenGatedDeltaNetAttention."
            "_output_projection (vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py), which"
            " OlmoHybridGatedDeltaNetAttention inherits. norm is vLLM's RMSNormGated as the layer builds"
            " it, group_size None and norm_before_gate True: per head of each token, in float32,"
            " x / sqrt(mean(x^2) + norm_eps) times norm_weight times act(z), act SiLU for silu and swish or"
            " the sigmoid, rounded once to core_attn_out's dtype, as its forward_native and FLA's"
            " fla_rms_norm_gated compute it. out_proj is vLLM's RowParallelLinear without bias at tensor"
            " parallel size 1, so no collective: the normed rows, flattened over the heads, times"
            " out_weight.T, rounded to bf16. core_attn_out and z are the method's arguments; the rest is what"
            " the layer holds: norm.weight, out_proj.weight, norm.eps, norm.activation,"
            " norm.norm_before_gate, out_proj.tp_size, out_proj's class name, out_proj.quant_method's class"
            " name and norm.group_size. Not taken: tensor parallelism, a quantized or weightless out_proj,"
            " out_proj wrapped by LoRA, activations other than bf16"
        ),
        inputs={
            "core_attn_out": Tensor(
                shape=(m, heads, d), dtypes=BF16, description="the core attention's output, a row a token"
            ),
            "z": Tensor(shape=(m, heads, d), dtypes=BF16, description="the output gate, a row a token"),
            "norm_weight": Tensor(
                shape=(d,), dtypes=(torch.bfloat16, torch.float32), description="norm.weight"
            ),
            "out_weight": Tensor(shape=(h, k), dtypes=BF16, description="out_proj.weight"),
            "norm_eps": Scalar(type=float, description="norm.eps"),
            "norm_activation": Scalar(
                type=str, values=("silu", "swish", "sigmoid"), description="norm.activation: the gate's"
            ),
            "norm_before_gate": Scalar(
                type=bool, values=(True,), description="norm.norm_before_gate: normalize, then gate"
            ),
            "tp_size": Scalar(type=int, values=(1,), description="out_proj.tp_size"),
            "out_proj_class": Scalar(
                type=str,
                values=("RowParallelLinear",),
                description="out_proj's class name: vLLM's or AKLR's RowParallelLinear, not a LoRA wrapper",
            ),
            "out_quant_method": Scalar(
                type=str,
                values=("UnquantizedLinearMethod",),
                description="the class name of out_proj.quant_method; a quantized layer is not taken",
            ),
            "norm_group_size": Scalar(
                type=int,
                optional=True,
                description="norm.group_size: None, one group a head; a call with groups is not taken",
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, h), dtypes=BF16, description="the layer's output, a new tensor", mutable=True
            ),
        },
    )

    reference = GDNOutputProjectionReference
    baseline = GDNOutputProjectionBaseline
    initializer = GDNOutputProjectionInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, out_proj's input is the heads flattened, and norm.group_size is None."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["k"] == sizes["heads"] * sizes["d"] and call["norm_group_size"] is None
