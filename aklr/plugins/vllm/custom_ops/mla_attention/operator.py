# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.mla_attention.baseline import DecodeConcatQuantFP8Baseline
from aklr.plugins.vllm.custom_ops.mla_attention.initializer import DecodeConcatQuantFP8Initializer
from aklr.plugins.vllm.custom_ops.mla_attention.reference import DecodeConcatQuantFP8Reference, fp8_dtype

tokens = Axis(name="tokens", description="decode tokens")
heads = Axis(name="heads", description="query heads on the GPU")
nope = Axis(
    name="nope", description="columns of decode_ql_nope: kv_lora_rank, or the whole query already joined"
)
rope = Axis(name="rope", description="columns of decode_q_pe: qk_rope_head_dim, or 0")
width = Axis(name="width", description="nope + rope")


class DecodeConcatQuantFP8(Operator):
    """vLLM's _DecodeConcatQuantFP8: MLA's decode query joined and quantized to fp8 with a static scale."""

    name = "vllm.mla_decode_concat_quant_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward of vLLM's _DecodeConcatQuantFP8, as MLAAttention builds it: static, per-tensor."
            " decode_q = clamp(cat(decode_ql_nope, decode_q_pe, dim=-1) * (1 / scale), +-FP8_MAX) in vLLM's"
            " fp8: e4m3fnuz with FP8_MAX 224 on gfx94x, else e4m3fn with 448; contiguous, a new tensor."
            " Calls with use_aiter set, which aiter's quant serves where vLLM enables the op, with padding"
            " or with scale_ub are left to vLLM. decode_ql_nope, decode_q_pe, scale and scale_ub are"
            " forward's arguments, scale_ub moved after the object's settings because it may be None;"
            " the rest are the object's, group_rows and group_cols the row and col of its group_shape."
        ),
        inputs={
            "decode_ql_nope": Tensor(
                shape=(tokens, heads, nope),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the latent query",
            ),
            "decode_q_pe": Tensor(
                shape=(tokens, heads, rope),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the rotary query",
            ),
            "scale": Tensor(
                shape=(), dtypes=(torch.float32,), description="the static query scale, the layer's _q_scale"
            ),
            "static": Scalar(type=bool, values=(True,), description="the object's static"),
            "group_rows": Scalar(type=int, values=(-1,), description="the object's group_shape.row"),
            "group_cols": Scalar(type=int, values=(-1,), description="the object's group_shape.col"),
            "use_aiter": Scalar(type=bool, values=(False,), description="the object's use_aiter"),
            "num_token_padding": Scalar(
                type=int, optional=True, description="the object's num_token_padding; only None"
            ),
            "scale_ub": Tensor(
                shape=(),
                dtypes=(torch.float32,),
                optional=True,
                description="forward's scale_ub; only None, as for static",
            ),
        },
        outputs={
            "decode_q": Tensor(
                shape=(tokens, heads, width),
                dtypes=(torch.float8_e4m3fn, torch.float8_e4m3fnuz),
                description="the joined query in fp8",
                mutable=True,
            ),
        },
    )

    reference = DecodeConcatQuantFP8Reference
    baseline = DecodeConcatQuantFP8Baseline
    initializer = DecodeConcatQuantFP8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for the two query parts of one dtype, without padding or scale_ub."""
        return (
            super().supports(call)
            and call["decode_ql_nope"].dtype == call["decode_q_pe"].dtype
            and call["num_token_padding"] is None
            and call["scale_ub"] is None
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """decode_q in vLLM's fp8 of the query's device, nope + rope columns wide."""
        ql_nope = call["decode_ql_nope"]
        token_count, head_count, nope_columns = ql_nope.shape
        columns = nope_columns + call["decode_q_pe"].shape[-1]
        return {
            "decode_q": torch.empty(
                token_count, head_count, columns, dtype=fp8_dtype(ql_nope.device), device="meta"
            )
        }
