# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang runs for DFlashMLP.forward today, up to its down projection."""

import types

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DflashMlpGateUpSiluBaseline"]


class DflashMlpGateUpSiluBaseline(OpBaseline):
    def baseline(self, *, x, weight, out=None):
        """gate_up_proj's UnquantizedLinearMethod.apply (MergedColumnParallelLinear.forward without a bias or an
        output gather: aiter's tuned bf16 GEMM, or AKLR's where it serves the shape) and the SiluAndMul act_fn
        (sglang's act_and_mul kernel), as DFlashMLP.forward calls them."""
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        gate_up = UnquantizedLinearMethod().apply(types.SimpleNamespace(weight=weight), x)
        return {"out": SiluAndMul()(gate_up)}
