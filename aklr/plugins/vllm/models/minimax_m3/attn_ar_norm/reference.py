# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention all-reduce and norm from the arithmetic, in float32, as the post-MoE norm's reference
(``minimax_m3.post_moe``) with the normed rows kept: the ranks' sum in rank order rounded to bf16 once, the residual
added in float32, the Gemma RMSNorm's row rounded to bf16, and its MXFP8 scales."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.minimax_m3.post_moe.reference import mx_scales

__all__ = ["MinimaxM3AttnArNormReference"]


def _bf16(x):
    return x.to(torch.bfloat16).float()


class MinimaxM3AttnArNormReference(DistOpReference):
    def reference(self, calls, rank):
        """The rows every rank gets: ``x_q_rows`` (normed, unquantized), ``x_scale``, ``normed`` and
        ``residual_out``."""
        call = calls[rank]
        device = call["hidden_states"].device
        h = None
        for c in calls:
            part = c["hidden_states"].float().to(device)
            h = part if h is None else h + part
        s = _bf16(h) + call["residual"].float()
        rstd = torch.rsqrt(s.square().mean(-1, keepdim=True) + call["eps"])
        y = _bf16(s * rstd * (1.0 + call["norm_weight"].float()))
        return {
            "x_q_rows": y,
            "x_scale": mx_scales(y),
            "normed": y.to(torch.bfloat16),
            "residual_out": s.to(torch.bfloat16),
        }

    def check(self, outputs, expected, schema):
        """x_q decoded with its scales against the reference's rows, under x_q's bound (a scale may be a step apart
        where a group's largest value sits at the rounding point, which moves its values with it, so neither is
        compared alone); the scales, the normed rows and residual_out under their own bounds."""
        bounds = {n: s.error_bounds[0][1] for n, s in schema.tensors().items() if s.error_bounds}
        failures = {}
        exponents = torch.exp2(outputs["x_scale"].float() - 127)
        decoded = (outputs["x_q"].float().unflatten(-1, (-1, 32)) * exponents.unsqueeze(-1)).flatten(-2)
        ok, why = bounds["x_q"].compare(decoded, expected["x_q_rows"])
        if not ok:
            failures["x_q"] = f"decoded with its scales: {why}"
        for name in ("x_scale", "normed", "residual_out"):
            ok, why = bounds[name].compare(outputs[name], expected[name])
            if not ok:
                failures[name] = why
        return failures
