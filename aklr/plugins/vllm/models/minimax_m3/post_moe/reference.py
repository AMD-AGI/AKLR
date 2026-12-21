# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-MoE all-reduce and norm from the arithmetic, in float32: the ranks' sum in rank order rounded to bf16 once
(the all-reduce's bf16 result), the residual added in float32, the Gemma RMSNorm's row rounded to bf16, and its MXFP8
scales by the rule every correct kernel follows (the group's amax rounded up from 1.75 x 2**e)."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["MinimaxM3PostMoeNormReference", "mx_scales"]


def _bf16(x):
    return x.to(torch.bfloat16).float()


def mx_scales(rows):
    """E8M0 scales of ``rows`` (float32, a group of 32 values a scale): the group's largest magnitude rounded up to a
    power of two from 1.75 x 2**e, its exponent less 8 (E4M3's largest), biased by 127, clamped to 0 .. 254."""
    amax = rows.unflatten(-1, (-1, 32)).abs().amax(-1)
    bits = (amax.view(torch.int32) + 0x200000) & -0x800000  # 0xFF800000 as int32
    exponent = torch.floor(torch.log2(bits.view(torch.float32)))
    return (exponent - 8).clamp(-127, 127).add(127).where(amax > 0, torch.zeros_like(amax)).to(torch.uint8)


class MinimaxM3PostMoeNormReference(DistOpReference):
    def reference(self, calls, rank):
        """The rows every rank gets: ``x_q_rows`` (y, unquantized), ``x_scale`` and ``residual_out``."""
        call = calls[rank]
        device = call["moe_out"].device
        h = None
        for c in calls:
            part = c["moe_out"].float().to(device)
            h = part if h is None else h + part
        s = _bf16(h) + call["residual"].float()
        rstd = torch.rsqrt(s.square().mean(-1, keepdim=True) + call["eps"])
        y = _bf16(s * rstd * (1.0 + call["norm_weight"].float()))
        return {"x_q_rows": y, "x_scale": mx_scales(y), "residual_out": s.to(torch.bfloat16)}

    def check(self, outputs, expected, schema):
        """x_q decoded with its scales (x_q times 2**(x_scale - 127), a scale a group) against the reference's rows,
        under x_q's bound: a scale may be a step apart where a group's largest value sits at the rounding point, which
        moves its values with it, so neither is compared alone; the scales under their own bound, residual_out under
        its."""
        bounds = {n: s.error_bounds[0][1] for n, s in schema.tensors().items() if s.error_bounds}
        failures = {}
        exponents = torch.exp2(outputs["x_scale"].float() - 127)
        decoded = (outputs["x_q"].float().unflatten(-1, (-1, 32)) * exponents.unsqueeze(-1)).flatten(-2)
        ok, why = bounds["x_q"].compare(decoded, expected["x_q_rows"])
        if not ok:
            failures["x_q"] = f"decoded with its scales: {why}"
        for name in ("x_scale", "residual_out"):
            ok, why = bounds[name].compare(outputs[name], expected[name])
            if not ok:
                failures[name] = why
        return failures
