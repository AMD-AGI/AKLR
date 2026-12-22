# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference, SNRCriterion
from aklr.core.operator.criteria import FP4_SNR
from aklr.plugins.aiter.fused_moe.layout import (
    RELU2,
    SILU,
    SITUV2,
    SWIGLU,
    SWIGLU_BF16_ROWS,
    SWIGLU_LIMIT,
    flat_scales,
    unshuffle_scale,
    unshuffle_weight,
)

_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_OUTPUT_DTYPES = (torch.bfloat16, torch.float16)
# SiTUv2's two activation formats have tighter error bounds than generic MXFP4 MoE.
_SITU_A4 = SNRCriterion(min_db=25)
_SITU_A8 = SNRCriterion(min_db=20)


def _weight(
    packed: torch.Tensor, scales: torch.Tensor, grid: torch.Tensor, flat: bool, gate_up: bool
) -> torch.Tensor:
    codes = unshuffle_weight(packed, flat, gate_up)
    pairs = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    values = grid[(pairs & 7).long()]
    signed = torch.where(pairs < 8, values, -values)
    raw = unshuffle_scale(scales, gate_up)[:, : signed.shape[1] // 32]
    factors = torch.exp2(raw.float() - 127).masked_fill(raw == 255, float("nan"))
    return (signed.unflatten(-1, (-1, 32)) * factors.unsqueeze(-1)).flatten(-2)


def _round_blocks(x: torch.Tensor, bits: int, grid: torch.Tensor) -> torch.Tensor:
    """Round each group of 32 to the activation format, then return it in FP32."""
    if bits == 16:
        return x
    blocks = x.unflatten(-1, (-1, 32))
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    finite = maximum.isfinite()
    maximum = torch.where(finite, maximum, 0.0)
    if bits == 8:
        mantissa, exponent = torch.frexp(maximum / 448.0)
        exponent = (exponent - 1 + (mantissa != 0.5).int()).clamp(-126, 127)
    else:
        mantissa, exponent = torch.frexp(maximum.clamp_min(1e-10))
        exponent = (exponent - 3 + (mantissa > 0.75).int()).clamp(-127, 127)
    scale = torch.where(finite, torch.exp2(exponent.float()), float("nan"))
    scaled = torch.where(finite, blocks, 0.0) / scale
    if bits == 8:
        rounded = scaled.to(torch.float8_e4m3fn).float()
    else:
        magnitude = scaled.abs()
        lo = torch.bucketize(magnitude, grid, right=True) - 1
        hi = (lo + 1).clamp_max(len(grid) - 1)
        below, above = magnitude - grid[lo], grid[hi] - magnitude
        up = (above < below) | ((above == below) & (hi % 2 == 0))
        rounded = torch.where(up, grid[hi], grid[lo]) * scaled.sign()
    return (rounded * scale).flatten(-2)


def _activate(projected: torch.Tensor, call: dict[str, Any]) -> torch.Tensor:
    if call["activation"] == RELU2:
        return torch.relu(projected).square()
    gate, up = projected.chunk(2, dim=-1)
    limit = call["swiglu_limit"]
    if call["activation"] == SWIGLU:
        limit = limit or SWIGLU_LIMIT
    if limit:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    if call["activation"] == SILU:
        return torch.nn.functional.silu(gate) * up
    if call["activation"] == SWIGLU:
        return gate * torch.sigmoid(1.702 * gate) * (up + 1)
    beta, linear_beta = call["beta"], call["linear_beta"]
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    return gate * (linear_beta * torch.tanh(up / linear_beta))


def _activation_bits(call: dict[str, Any]) -> int:
    if call["activation"] == SITUV2:
        return 8 if call["gate_mode"] == "interleave" else 4
    if call["gate_mode"] == "interleave" or call["activation"] == RELU2:
        return 16
    if call["activation"] == SWIGLU and call["hidden_states"].shape[0] < SWIGLU_BF16_ROWS:
        return 16
    return 4


class FusedMoEReference(Reference):
    """Decode the routed experts one at a time and accumulate their weighted projections in FP32."""

    criteria = {"output": dict.fromkeys(_OUTPUT_DTYPES, FP4_SNR)}

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        criterion = FP4_SNR
        if expected["activation"] == SITUV2:
            criterion = _SITU_A8 if _activation_bits(expected) == 8 else _SITU_A4
        self.criteria = {"output": dict.fromkeys(_OUTPUT_DTYPES, criterion)}
        return super().check(actual, expected)

    def run(self, **call: Any) -> torch.Tensor:
        hidden = call["hidden_states"]
        ids = call["topk_ids"].long()
        mask = call["expert_mask"]
        if mask is not None:
            slots = mask.long().cumsum(0) - 1
            ids = torch.where(mask[ids] == 1, slots[ids], -1)
        if call["num_local_tokens"] is not None:
            ids[int(call["num_local_tokens"][0]) :] = -1
        flat = flat_scales(call["activation"], call["gate_mode"])
        gate_up = call["gate_mode"] == "interleave"
        w1, w2 = call["w1"], call["w2"]
        s1 = call["w1_scale"].view(*w1.shape[:2], -1)
        s2 = call["w2_scale"].view(*w2.shape[:2], -1)
        grid = torch.tensor(_MAGNITUDES, dtype=torch.float32, device=hidden.device)
        bits = _activation_bits(call)
        weights = call["topk_weight"].float()
        early = call["doweight_stage1"]
        dtype = call["dtype"] or hidden.dtype
        x = _round_blocks(hidden.float(), bits, grid)
        out = x.new_zeros((*ids.shape, x.shape[-1]))
        for expert in ids.unique().tolist():
            if expert < 0:
                continue
            routed = ids == expert
            tokens = routed.nonzero(as_tuple=True)[0]
            projected = x[tokens] @ _weight(w1[expert], s1[expert], grid, flat, gate_up).mT
            if early:
                projected = projected * weights[routed].unsqueeze(-1)
            gated = _activate(projected, call).to(dtype).float()
            out[routed] = (
                _round_blocks(gated, bits, grid) @ _weight(w2[expert], s2[expert], grid, flat, False).mT
            )
        if not early:
            out = out * weights.unsqueeze(-1)
        result = out.sum(dim=1).to(dtype)
        return result if call["output"] is None else call["output"].copy_(result)
