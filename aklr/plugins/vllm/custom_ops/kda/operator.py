# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.kda.baseline import GatedNormBaseline
from aklr.plugins.vllm.custom_ops.kda.initializer import GatedNormInitializer
from aklr.plugins.vllm.custom_ops.kda.reference import GatedNormReference

batch = Axis(name="batch", description="sequences in the batch")
tokens = Axis(name="tokens", description="tokens per sequence")
heads = Axis(name="heads", description="local KDA heads")
width = Axis(name="width", description="channels in one head")


class FusedRMSNormGated(Operator):
    """Normalize KDA outputs per head and gate them with the output projection's activation."""

    name = "vllm.kda_fused_rms_norm_gated@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="RMSNorm over the last dimension followed by an elementwise sigmoid or SiLU gate.",
        inputs={
            "x": Tensor(
                shape=(batch, tokens, heads, width), dtypes=(torch.bfloat16,), description="KDA output"
            ),
            "g": Tensor(
                shape=(tokens, heads, width), dtypes=(torch.bfloat16,), description="gate logits from g_proj"
            ),
            "eps": Scalar(type=float, description="variance stabilization"),
            "activation": Scalar(
                type=str, values=("sigmoid", "swish", "silu"), description="gate activation"
            ),
            "weight": Tensor(
                shape=(width,), dtypes=(torch.bfloat16,), optional=True, description="norm scale"
            ),
            "residual": Tensor(
                shape=(batch, tokens, heads, width),
                dtypes=(torch.bfloat16,),
                optional=True,
                description="native path only",
            ),
            "prenorm": Scalar(type=bool, values=(False,), description="return the normalized output alone"),
            "residual_in_fp32": Scalar(type=bool, description="residual storage precision"),
        },
        outputs={
            "out": Tensor(
                shape=(batch, tokens, heads, width),
                dtypes=(torch.bfloat16,),
                mutable=True,
                description="gated output",
            ),
            "residual_out": Tensor(
                shape=(batch, tokens, heads, width),
                dtypes=(torch.bfloat16,),
                optional=True,
                mutable=True,
                description="absent outside prenorm",
            ),
        },
    )
    reference = GatedNormReference
    baseline = GatedNormBaseline
    initializer = GatedNormInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return super().supports(call) and call["x"].shape[0] == 1 and call["residual"] is None

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Only the gated output is returned outside prenorm."""
        return {"out": torch.empty_like(call["x"], device="meta")}
