# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MoE sorting kernel — drop-in replacement for CK/Opus moe_sorting_fwd.

Provides `flydsl_moe_sorting_fwd()` with the same signature as
`aiter.moe_sorting_fwd()` so it can be used as a direct dispatch target
in `_moe_sorting_impl()`.

Workspace is pre-allocated here (not inside the kernel) so that CUDA graph
capture sees deterministic allocations.
"""

import torch


def flydsl_moe_sorting_fwd(
    topk_ids,
    topk_weights,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    num_experts,
    unit_size,
    expert_mask=None,
    num_local_tokens=None,
    remap_mask=None,
    token_quant=None,
):
    """Returns True when the sort also quantized the tokens (``token_quant``, see ``moe_sorting_flydsl``). With
    ``remap_mask`` it sorts over the ``num_experts`` experts the mask enables, or, where that path does not apply,
    over all ``remap_mask.shape[0]`` experts under the mask (same outputs)."""
    from .moe_sorting_kernel import moe_sorting_flydsl, moe_sorting_get_workspace_size

    M = topk_ids.shape[0]
    topk = topk_ids.shape[1]
    device = topk_ids.device
    if remap_mask is not None and (
        expert_mask is not None
        or num_local_tokens is not None
        or moe_sorting_get_workspace_size(M, num_experts, topk, unit_size) == 0
    ):
        num_experts, expert_mask, remap_mask = remap_mask.shape[0], remap_mask, None

    # Pre-allocate workspace (cached per device for CUDA graph compatibility).
    # A larger workspace can satisfy smaller requests, so we keep the largest seen.
    ws_size = moe_sorting_get_workspace_size(M, num_experts, topk, unit_size)
    # The sorting kernels clear what they read of it, so a call's own allocation serves.
    workspace = (
        torch.empty(ws_size, dtype=torch.int32, device=device) if ws_size > 0 else None
    )

    return moe_sorting_flydsl(
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        num_experts,
        unit_size,
        expert_mask,
        num_local_tokens,
        workspace,
        remap_mask=remap_mask,
        token_quant=token_quant if remap_mask is not None else None,
    )
