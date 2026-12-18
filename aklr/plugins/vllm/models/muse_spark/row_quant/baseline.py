# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the same rows in its own Ulysses step (``MuseSparkMoE._gather_mxfp4``, before its
gathers): the pre-expert norm's module, which is its fused RMSNorm kernel on contiguous rows, then aiter's
``per_1x32_f4_quant_hip``. vLLM keeps the two tensors that returns apart and gathers each; nothing packs them, so
the timed call does not either."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MuseSparkRowQuantBaseline"]


class MuseSparkRowQuantBaseline(OpBaseline):
    def baseline(self, *, hidden_states, norm_weight, eps=1e-6, gain_center=1.0, packed=None):
        """vLLM's norm and aiter's quantization on the call, timed as vLLM runs them; not the op's output: vLLM
        has the rows' fp4 pairs and their scales as two tensors, not ``packed``."""
        from aiter.ops.quant import per_1x32_f4_quant_hip
        from vllm.models.muse_spark.common.ops.fused_rmsnorm import fused_rmsnorm_fwd

        # MuseSparkRMSNorm.forward's call for the pre-expert norm (a zero-centered gain, no input scale)
        normed = fused_rmsnorm_fwd(
            hidden_states,
            norm_weight,
            eps,
            out_dtype=hidden_states.dtype,
            gain_center=gain_center,
            input_scale=False,
            use_kahan_summation=True,
        )
        per_1x32_f4_quant_hip(normed.contiguous(), shuffle=False)
        return {}
