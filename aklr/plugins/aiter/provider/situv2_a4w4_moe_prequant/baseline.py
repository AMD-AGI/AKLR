# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""aiter's fused_moe as vLLM's Kimi-K3 calls it with the activations already MXFP4 (hidden_states fp4x2, their e8m0
scales as a1_scale, the output dtype named), in the environment the recipe runs it with (VLLM_ROCM_USE_AITER_MOE_SITUV2=1,
which vLLM turns into AITER_SITUV2_A4W4=1; AITER_FLYDSL_STAGE2_FP8=1)."""

import os

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Situv2A4w4MoePrequantBaseline"]

_ENV = {"AITER_SITUV2_A4W4": "1", "AITER_SITUV2_A8W4": "0", "AITER_FLYDSL_STAGE2_FP8": "1"}


class Situv2A4w4MoePrequantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        a1_scale,
        beta,
        linear_beta,
        out_dtype=None,
        out=None,
    ):
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        saved = {var: os.environ.get(var) for var in _ENV}
        os.environ.update(_ENV)
        try:
            return {
                "out": fused_moe(
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation=ActivationType.Situv2,
                    quant_type=QuantType.per_1x32,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    a1_scale=a1_scale,
                    dtype=torch.bfloat16 if out_dtype is None else out_dtype,
                    swiglu_limit=0.0,
                    beta=beta,
                    linear_beta=linear_beta,
                    gate_mode="separated",
                )
            }
        finally:
            for var, value in saved.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value
