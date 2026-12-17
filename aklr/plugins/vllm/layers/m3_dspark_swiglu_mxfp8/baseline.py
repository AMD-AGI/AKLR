# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs between the draft MLP's two GEMMs: ``SiluAndMulWithClamp`` (on ROCm its native torch statements,
alpha and beta away from 1 and 0), then the MXFP8 quant the down projection's kernel applies to a bf16 input
(``mxfp8_e4m3_quantize``)."""

from types import SimpleNamespace

from aklr.core.contract.baseline import OpBaseline

__all__ = ["M3DsparkSwigluMxfp8Baseline"]


class M3DsparkSwigluMxfp8Baseline(OpBaseline):
    def baseline(self, *, gate_up, limit, alpha, beta, x_q=None, x_scale=None):
        """vLLM's x_q and x_scale."""
        try:
            from vllm.model_executor.layers.activation import SiluAndMulWithClamp
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        except ImportError as e:
            raise NotImplementedError("vLLM's draft MLP activation and MXFP8 quant need vLLM") from e
        # the layer's own statements on its three settings: a CustomOp is built only inside vLLM's config context
        layer = SimpleNamespace(swiglu_limit=float(limit), alpha=float(alpha), beta=float(beta))
        act = SiluAndMulWithClamp.forward_native(layer, gate_up)
        q, s = mxfp8_e4m3_quantize(act)
        result = {"x_q": q, "x_scale": s.view(x_scale.dtype if x_scale is not None else s.dtype)}
        # vLLM's own tensors, in the outputs' shapes: the bench reads them from here, and hands this baseline x_q (a
        # required output) as it hands the kernel; a copy into it would be one vLLM never makes, in every ratio
        for name, given in (("x_q", x_q), ("x_scale", x_scale)):
            if given is not None:
                result[name] = result[name].reshape(given.shape)
        return result
