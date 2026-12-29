# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.layer_post.baseline import KimiK3LayerPostBaseline
from aklr.plugins.vllm.models.kimi_k3.layers.layer_post.initializer import KimiK3LayerPostInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.layer_post.reference import KimiK3LayerPostReference
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
b = Axis(name="b", description="blocks the residual has room for")
values = Axis(name="values", description="the values of this rank's heads")
n = Axis(name="n", description="routed experts")
latent = Axis(name="latent", description="the routed experts' width")
shared_g = Axis(name="shared_g", description="rows of the shared experts' gate and up")
shared_inner = Axis(name="shared_inner", description="the shared experts' inner width on this rank")
g = Axis(name="g", description="rows of a routed expert's gate and up")
latent_bytes = Axis(name="latent_bytes", description="latent / 2")
inner_bytes = Axis(name="inner_bytes", description="a routed expert's inner width on this rank / 2")
latent_groups = Axis(name="latent_groups", description="latent / 32")
inner_groups = Axis(
    name="inner_groups", description="a routed expert's inner width on this rank / 32, up to a multiple of 8"
)
columns = Axis(name="columns", description="the hidden columns this rank projects to")


class KimiK3LayerPost(DistOperator):
    """A latent MoE layer of Kimi-K3 from its attention's output on."""

    name = "vllm.kimi_k3_layer_post@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "attended = the sum over the ranks of core @ o_weight.T, each rank's rounded to bf16, and so the"
            " sum. p = prefix + attended rounded to bf16, or attended where starts_block, which then does not"
            " read prefix; prefix then holds p. A row r of blocks[:, :num_blocks] and p scores sum(r *"
            " res_norm_weight * res_qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows weighted by"
            " the softmax of their scores. x = mix * rsqrt(mean(mix ** 2) + eps) * post_norm_weight, in"
            " float32 up to its rounding to bf16.\n"
            "score = sigmoid(x @ gate_weight.T) in float32; a token's experts are the top_k of the largest"
            " score + expert_bias, weighted by their scores / their sum. situ(gate, up) = beta * tanh(gate /"
            " beta) * sigmoid(gate) * linear_beta * tanh(up / linear_beta). z = x @ down_weight.T rounded to"
            " bf16. An expert's output is inner @ w2.T, inner = situ(z @ w1.T's first g / 2 columns, its"
            " last), z and inner each quantized to MXFP4: 32 values a scale. fused = the experts' weighted"
            " sum. shared = situ(x @ shared_gate_up_weight.T's halves) @ shared_down_weight.T, each product"
            " and the activation rounded to bf16.\n"
            "y = the sum of fused over the ranks; normed = y * rsqrt(mean(y ** 2) + eps) *"
            " latent_norm_weight; normed @ up_weight.T is added to this rank's columns of shared, rank *"
            " columns and on. out = the sum of shared over the ranks, the same on every rank."
            " Each is rounded to bf16. This is vLLM's KimiDecoderLayer.forward_attn_residual from the"
            " attention's o_proj on"
            " (vllm/models/kimi_k3/amd/linear.py), with AITER's MXFP4 experts"
        ),
        inputs={
            "core": Tensor(
                shape=(m, values), dtypes=(torch.bfloat16,), description="o_proj's input on this rank"
            ),
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "blocks": Tensor(
                shape=(m, b, h), dtypes=(torch.bfloat16,), description="the sums of the blocks before"
            ),
            "o_weight": Tensor(shape=(h, values), dtypes=(torch.bfloat16,), description="o_proj.weight"),
            "res_norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="mlp_res_norm.weight"
            ),
            "res_qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="mlp_res_proj's one row"
            ),
            "post_norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="post_attention_layernorm.weight"
            ),
            "gate_weight": Tensor(shape=(n, h), dtypes=(torch.bfloat16,), description="gate.weight"),
            "expert_bias": Tensor(
                shape=(n,), dtypes=(torch.float32,), description="gate.e_score_correction_bias"
            ),
            "down_weight": Tensor(
                shape=(latent, h), dtypes=(torch.bfloat16,), description="routed_expert_down_proj.weight"
            ),
            "shared_gate_up_weight": Tensor(
                shape=(shared_g, h),
                dtypes=(torch.bfloat16,),
                description="shared_experts.gate_up_proj.weight",
            ),
            "shared_down_weight": Tensor(
                shape=(h, shared_inner),
                dtypes=(torch.bfloat16,),
                description="shared_experts.down_proj.weight",
            ),
            "w1": Tensor(
                shape=(n, g, latent_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description=(
                    "the routed experts' gate rows, then up rows, two codes a byte, each expert's in tiles of"
                    " 16 rows x 16 bytes, as AITER's shuffle_weight leaves them"
                ),
            ),
            "w1_scale": Tensor(
                shape=(n, g, latent_groups),
                dtypes=(torch.uint8,),
                description="w1's scales, as AITER's shuffle_scale leaves them",
            ),
            "w2": Tensor(
                shape=(n, latent, inner_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description="the routed experts' down projections, laid out as w1",
            ),
            "w2_scale": Tensor(
                shape=(n, latent, inner_groups),
                dtypes=(torch.uint8,),
                description="w2's scales, laid out as w1_scale",
            ),
            "latent_norm_weight": Tensor(
                shape=(latent,), dtypes=(torch.bfloat16,), description="routed_expert_norm.weight"
            ),
            "up_weight": Tensor(
                shape=(columns, latent),
                dtypes=(torch.bfloat16,),
                description="this rank's rows of routed_expert_up_proj.weight",
            ),
            "top_k": Scalar(type=int, description="the routes of a token"),
            "beta": Scalar(type=float, description="activation_situ_beta"),
            "linear_beta": Scalar(type=float, description="activation_situ_linear_beta"),
            "num_blocks": Scalar(type=int, description="the blocks read, one this layer started included"),
            "starts_block": Scalar(type=bool, description="whether this layer started a block"),
            "eps": Scalar(type=float, description="the variance_epsilon of all three norms"),
        },
        outputs={
            "out": Tensor(
                shape=(m, h), dtypes=(torch.bfloat16,), description="the MoE's output", mutable=True
            ),
        },
    )

    reference = KimiK3LayerPostReference
    baseline = KimiK3LayerPostBaseline
    initializer = KimiK3LayerPostInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks holds the blocks read, and the tensors are contiguous."""
        return (
            super().supports(call)
            and bool(call["num_blocks"] <= call["blocks"].shape[1])
            and is_dense(call, blocks=2)
        )
