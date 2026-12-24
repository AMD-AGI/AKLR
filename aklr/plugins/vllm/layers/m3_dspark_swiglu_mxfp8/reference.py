# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft MLP's SwiGLU-OAI and MXFP8 quant from the arithmetic, in float32: the activation of the clamped
gate and up halves, and its E8M0 scales, one a group of 32 values, by the rule vLLM's MXFP8 quant follows (the
exponent of the group's largest magnitude over E4M3's largest, rounded up)."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["M3DsparkSwigluMxfp8Reference"]

_E4M3_MAX = 448.0


def _scales(rows):
    """E8M0 scales of ``rows`` (float32): ceil(log2(amax / 448)) biased by 127, clamped to 0 .. 254; a group of
    zeros at the smallest normal float32's exponent, as the kernels floor amax."""
    amax = rows.unflatten(-1, (-1, 32)).abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny)
    return torch.ceil(torch.log2(amax / _E4M3_MAX)).add(127).clamp(0, 254).to(torch.uint8)


class M3DsparkSwigluMxfp8Reference(OpReference):
    def reference(self, *, gate_up, limit, alpha, beta, **_):
        """The activation's rows (``x_q_rows``, unquantized) and their scales."""
        inter = gate_up.shape[-1] // 2
        g = gate_up.float()
        gate = g[:, :inter].clamp(max=limit)
        up = g[:, inter:].clamp(min=-limit, max=limit)
        act = gate * torch.sigmoid(alpha * gate) * (up + beta)
        return {"x_q_rows": act, "x_scale": _scales(act)}

    def check(self, outputs, expected, schema):
        """x_q decoded with its scales (x_q times 2**(x_scale - 127), a scale a group) against the reference's rows,
        under x_q's bound: a scale may be a step apart where a group's largest value sits at a power of two, which
        moves its values with it, so neither is compared alone; the scales under their own bound."""
        bounds = {n: s.error_bounds[0][1] for n, s in schema.tensors().items() if s.error_bounds}
        failures = {}
        exponents = torch.exp2(outputs["x_scale"].float() - 127)
        decoded = (outputs["x_q"].float().unflatten(-1, (-1, 32)) * exponents.unsqueeze(-1)).flatten(-2)
        ok, why = bounds["x_q"].compare(decoded, expected["x_q_rows"])
        if not ok:
            failures["x_q"] = f"decoded with its scales: {why}"
        ok, why = bounds["x_scale"].compare(outputs["x_scale"], expected["x_scale"])
        if not ok:
            failures["x_scale"] = why
        return failures
