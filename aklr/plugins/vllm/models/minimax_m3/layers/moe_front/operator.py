# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.moe_front.baseline import MiniMaxM3MoEFrontBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.moe_front.initializer import MiniMaxM3MoEFrontInitializer
from aklr.plugins.vllm.models.minimax_m3.layers.moe_front.reference import MiniMaxM3MoEFrontReference
from aklr.plugins.vllm.models.minimax_m3.layout import is_dense

m = Axis(name="m", description="tokens, the same on every rank")
h = Axis(name="h", description="hidden size")
n = Axis(name="n", description="routed experts")
groups = Axis(name="groups", description="32-groups of h, an MXFP8 scale each")
r = Axis(name="r", description="routes of a token: top_k")
entries = Axis(name="entries", description="places for the sorted routes with their padding")
blocks = Axis(name="blocks", description="blocks of 16 entries")
two = Axis(name="two", description="2")


class MiniMaxM3MoEFront(DistOperator):
    """The front of a MiniMax-M3 layer's MoE half in a decode step."""

    name = "vllm.minimax_m3_moe_front@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "total = bf16(the sum of the ranks' hidden_states) + residual, in float32; residual_out ="
            " bf16(total); normed = bf16(total * rsqrt(mean(total ** 2 over h) + eps) * (1 + norm_weight))."
            " x_q, x_scale = normed in MXFP8: the scale of 32 columns is 2 ** (e - 8), e the exponent of"
            " their largest magnitude, one more from 1.75 * 2 ** e up, and the codes are the columns over it,"
            " to the nearest e4m3. score = sigmoid(normed @ router_weight.T), in float32; a token's topk_ids"
            " are the top_k experts of the largest score + expert_bias, in any order; its topk_weights are"
            " their scores, without the bias, / their sum * route_scale. sorted_ids, sorted_weights,"
            " sorted_expert_ids and num_valid_ids are the routes sorted by expert, as aiter's moe_sorting"
            " gives them to its MoE at a block of 16: an entry is route << 24 | token, an expert's in the"
            " order of the tokens and padded to whole blocks with top_k << 24 | m at weight 0; places past"
            " num_valid_ids[0] may hold anything. moe_buf is zeros. This is what vLLM's DecodeGlue.launch"
            " (vllm/models/minimax_m3/amd/glue/decode.py) computes, the all-reduce of the tensor parallel"
            " group included. Every rank returns the same bits, but where a place may hold anything"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="this rank's output of the attention's projection, before the sum over the ranks",
            ),
            "residual": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the residual before the attention, the same on every rank",
            ),
            "norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="post_attention_layernorm.weight, zero-centred about 1",
            ),
            "router_weight": Tensor(shape=(n, h), dtypes=(torch.float32,), description="gate.weight"),
            "expert_bias": Tensor(
                shape=(n,),
                dtypes=(torch.float32,),
                description="e_score_correction_bias: added to the scores to pick the experts by",
            ),
            "eps": Scalar(type=float, description="post_attention_layernorm.variance_epsilon"),
            "top_k": Scalar(type=int, description="the routes of a token"),
            "route_scale": Scalar(type=float, description="routed_scaling_factor"),
        },
        outputs={
            "residual_out": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the residual after the attention",
                mutable=True,
            ),
            "normed": Tensor(
                shape=(m, h), dtypes=(torch.bfloat16,), description="the routed experts' input", mutable=True
            ),
            "x_q": Tensor(
                shape=(m, h),
                dtypes=(torch.float8_e4m3fn,),
                description="the shared expert's input, normed in MXFP8: its codes",
                mutable=True,
            ),
            "x_scale": Tensor(
                shape=(m, groups),
                dtypes=(torch.uint8,),
                description="x_q's e8m0 scales: 2 ** (byte - 127) for 32 columns",
                mutable=True,
            ),
            "topk_ids": Tensor(
                shape=(m, r), dtypes=(torch.int32,), description="each route's expert", mutable=True
            ),
            "topk_weights": Tensor(
                shape=(m, r), dtypes=(torch.float32,), description="each route's weight", mutable=True
            ),
            "sorted_ids": Tensor(
                shape=(entries,),
                dtypes=(torch.int32,),
                description="the routes sorted by expert",
                mutable=True,
            ),
            "sorted_weights": Tensor(
                shape=(entries,),
                dtypes=(torch.float32,),
                description="the weight of each entry",
                mutable=True,
            ),
            "sorted_expert_ids": Tensor(
                shape=(blocks,), dtypes=(torch.int32,), description="the expert of each block", mutable=True
            ),
            "num_valid_ids": Tensor(
                shape=(two,),
                dtypes=(torch.int32,),
                description="the entries with their padding, then m",
                mutable=True,
            ),
            "moe_buf": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="zeros, for the experts to add to",
                mutable=True,
            ),
        },
    )

    reference = MiniMaxM3MoEFrontReference
    baseline = MiniMaxM3MoEFrontBaseline
    initializer = MiniMaxM3MoEFrontInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        (m, h), n, top_k = call["hidden_states"].shape, call["router_weight"].shape[0], call["top_k"]
        entries = (m * top_k + n * 16 - top_k + 15) // 16 * 16  # as aiter's moe_sorting allocates them
        shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "residual_out": ((m, h), torch.bfloat16),
            "normed": ((m, h), torch.bfloat16),
            "x_q": ((m, h), torch.float8_e4m3fn),
            "x_scale": ((m, h // 32), torch.uint8),
            "topk_ids": ((m, top_k), torch.int32),
            "topk_weights": ((m, top_k), torch.float32),
            "sorted_ids": ((entries,), torch.int32),
            "sorted_weights": ((entries,), torch.float32),
            "sorted_expert_ids": ((entries // 16,), torch.int32),
            "num_valid_ids": ((2,), torch.int32),
            "moe_buf": ((m, h), torch.bfloat16),
        }
        return {
            name: torch.empty(shape, dtype=dtype, device="meta") for name, (shape, dtype) in shapes.items()
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        return super().supports(call) and is_dense(call)
