# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.mm_encoder_attention.baseline import AttentionBaseline
from aklr.plugins.vllm.custom_ops.mm_encoder_attention.reference import AttentionReference

batch = Axis(name="batch", description="batch size")
tokens = Axis(name="tokens", description="tokens per image")
heads = Axis(name="heads", description="query heads")
kv_heads = Axis(name="kv_heads", description="key and value heads")
width = Axis(name="width", description="channels per head")
lengths = Axis(name="lengths", description="sequence metadata entries")


class MMEncoderAttention(Operator):
    """Dense non-causal vision attention with equal query and key sequence lengths."""

    name = "vllm.mm_encoder_attention@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="Softmax of scaled Q times transposed K, applied to V per query head.",
        inputs={
            "query": Tensor(
                shape=(batch, tokens, heads, width), dtypes=(torch.bfloat16,), description="queries"
            ),
            "key": Tensor(
                shape=(batch, tokens, kv_heads, width), dtypes=(torch.bfloat16,), description="keys"
            ),
            "value": Tensor(
                shape=(batch, tokens, kv_heads, width), dtypes=(torch.bfloat16,), description="values"
            ),
            "num_heads": Scalar(type=int, description="configured query heads"),
            "num_kv_heads": Scalar(type=int, description="configured key/value heads"),
            "head_size": Scalar(type=int, description="configured head dimension"),
            "scale": Scalar(type=float, description="scale applied to logits"),
            "fp8_enabled": Scalar(type=bool, values=(False,), description="FP8 paths stay with the engine"),
            "cu_seqlens": Tensor(
                shape=(lengths,), dtypes=(torch.int32,), optional=True, description="packed offsets"
            ),
            "max_seqlen": Tensor(
                shape=(), dtypes=(torch.int32,), optional=True, description="packed maximum"
            ),
            "sequence_lengths": Tensor(
                shape=(batch,), dtypes=(torch.int32,), optional=True, description="lengths"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(batch, tokens, heads, width),
                dtypes=(torch.bfloat16,),
                description="attended values",
                mutable=True,
            ),
        },
    )
    reference = AttentionReference
    baseline = AttentionBaseline
    initializer = Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if any(call[key] is not None for key in ("cu_seqlens", "max_seqlen", "sequence_lengths")):
            return False
        return (
            super().supports(call)
            and call["query"].shape[-2:] == (call["num_heads"], call["head_size"])
            and call["key"].shape[-2] == call["num_kv_heads"]
            and call["num_kv_heads"] > 0
            and call["num_heads"] % call["num_kv_heads"] == 0
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        # The native fallback also accepts flattened three-dimensional inputs.
        return {"out": torch.empty(call["query"].shape, dtype=call["query"].dtype, device="meta")}
