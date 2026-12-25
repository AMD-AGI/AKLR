# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang 1.0.0's gate-up of Kimi-K3's large batches, ``k3_a8w4_gfx950._gateup``, on kimi_k3_a8w4_gateup at the calls
a schema of it serves. Its two callers reach it through the module's name: ``k3_a8w4_moe`` and AKLR's row-sharded
tail. Every other call is SGLang's, decided before anything is launched; no tensor's data is read. The op's key
takes the outputs, so their buffers are allocated, unfilled, before it is asked."""

import logging

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.hook import sglang_route

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()


def _log_once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning(message)


def operands(a, a_scale, w13, w13_scale, block_m: int, beta: float, linear_beta: float) -> dict | None:
    """The op's inputs as views of SGLang's tensors, or None where the call is not the op's: another block size or
    activation, operands not dense, or weights not the preshuffled experts'. SGLang holds every operand as bytes."""
    import torch

    if block_m != 64 or float(beta) != 4.0 or float(linear_beta) != 25.0:
        return None
    if not (a.dim() == 2 and a_scale.dim() == 2 and w13.dim() == 3 and w13_scale.dim() == 2):
        return None
    if not (
        a.is_contiguous() and a_scale.is_contiguous() and w13.is_contiguous() and w13_scale.is_contiguous()
    ):
        return None
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return None
    weight = w13.view(torch.float4_e2m1fn_x2)
    weight.is_shuffled = True  # the a8w4 experts as SGLang holds them, gate and up interleaved
    return {
        "a": a.view(torch.float8_e4m3fn),
        "a_scale": a_scale.view(torch.float8_e8m0fnu),
        "w13": weight,
        "w13_scale": w13_scale.view(torch.float8_e8m0fnu),
    }


@sglang_route("sglang.kernels.ops.moe.k3_a8w4_gfx950._gateup", versions=("1.0.0",), around=True)
def gateup(
    orig, a, a_scale, w13, w13_scale, sorted_ids, expert_ids, num_valid, *, block_m, beta, linear_beta
):
    def sglangs():
        return orig(
            a,
            a_scale,
            w13,
            w13_scale,
            sorted_ids,
            expert_ids,
            num_valid,
            block_m=block_m,
            beta=beta,
            linear_beta=linear_beta,
        )

    held = operands(a, a_scale, w13, w13_scale, block_m, beta, linear_beta)
    if held is None:
        return sglangs()
    import torch

    from aklr.plugins.sglang.models.kimi_k3.a8w4_gateup.api import kimi_k3_a8w4_gateup

    rows, inter_dim = expert_ids.shape[0] * block_m, w13.shape[1] // 2
    # fresh buffers, as SGLang's own call allocates its outputs: neither aliases an input
    call = dict(held, sorted_ids=sorted_ids, expert_ids=expert_ids, num_valid=num_valid)
    inter = torch.empty(rows, inter_dim, dtype=torch.float8_e4m3fn, device=a.device)
    inter_scale = torch.empty(rows, inter_dim // 32, dtype=torch.float8_e8m0fnu, device=a.device)
    reason = kimi_k3_a8w4_gateup.fallback_reason(**call, inter=inter, inter_scale=inter_scale)
    if reason is not None:
        _log_once(f"aklr kimi_k3 gate-up falls back at {a.shape[0]} tokens: {reason.value}")
        del inter, inter_scale  # sglang allocates its own
        return sglangs()
    out = kimi_k3_a8w4_gateup(**call, inter=inter, inter_scale=inter_scale)
    if isinstance(out, FallbackReason):
        _log_once(f"aklr kimi_k3 gate-up falls back at {a.shape[0]} tokens: {out.value}")
        del inter, inter_scale
        return sglangs()
    _log_once(f"aklr kimi_k3 gate-up serves {a.shape[0]} tokens")
    return inter.view(torch.uint8), inter_scale.view(torch.uint8)
