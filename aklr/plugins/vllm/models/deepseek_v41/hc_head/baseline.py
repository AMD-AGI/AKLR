# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs on ROCm for the same work, with its own functions: ``DSparkDeepseekV4Model.forward``'s
``mhc_post_torch`` after the last layer, then ``DeepseekV4DecoderLayer._hc_collapse`` (``hc_collapse_triton``)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["HcHeadBaseline"]


class HcHeadBaseline(OpBaseline):
    def baseline(self, *, x, residual, post, comb, pre, out=None):
        from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
        from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton

        return {"out": hc_collapse_triton(mhc_post_torch(x, residual, post, comb), pre)}
