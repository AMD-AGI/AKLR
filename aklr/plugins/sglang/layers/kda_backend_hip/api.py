# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.kda_backend_hip.contract import (
    KDA_CHAIN_VERIFY_RING,
    KDA_CHAIN_VERIFY_SNAPSHOTS,
)

__all__ = ["kda_chain_verify_ring", "kda_chain_verify_snapshots"]


@api(KDA_CHAIN_VERIFY_RING)
def kda_chain_verify_ring(
    mixed_qkv,
    conv_weight,
    conv_state,
    cache_indices,
    conv_window,
    window_indices,
    a,
    b,
    a_log,
    dt_bias,
    ssm_state,
    ring_v,
    ring_k,
    ring_g,
    ring_beta,
    scale=128**-0.5,
    lower_bound=None,
    softplus_beta=None,
    softplus_threshold=None,
    output=None,
): ...


@api(KDA_CHAIN_VERIFY_SNAPSHOTS)
def kda_chain_verify_snapshots(
    mixed_qkv,
    conv_weight,
    conv_state,
    cache_indices,
    conv_window,
    window_indices,
    a,
    b,
    a_log,
    dt_bias,
    ssm_state,
    state_snapshots,
    storage="row_major",
    scale=128**-0.5,
    lower_bound=None,
    softplus_beta=None,
    softplus_threshold=None,
    output=None,
): ...


def _octet_rows(rows):
    """Whether (n, width) rows are dense, a multiple of 8 elements apart and start a 16-byte word."""
    return rows.stride(1) == 1 and rows.stride(0) % 8 == 0 and rows.data_ptr() % 16 == 0


@sglang_route(
    "sglang.kernels.ops.attention.linear.kda_verify_gfx950.kda_verify_gfx950",
    versions=("0.5.24.dev809", "1.0.0"),
)
def _kda_verify_gfx950(
    mixed_qkv,
    conv_weight,
    conv_state,
    intermediate_conv_window,
    intermediate_state_indices,
    a,
    b,
    A_log,  # noqa: N803 -- sglang's name
    dt_bias,
    ssm_states,
    cache_indices,
    intermediate_states_buffer,
    scale,
    T,  # noqa: N803 -- sglang's name
    num_q_heads,
    num_v_heads,
    head_k_dim,
    head_v_dim,
    lower_bound=None,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    use_qk_l2norm_in_kernel=True,
    cache_ring=False,
    replayssm_rawv=None,
    replayssm_rawk=None,
    replayssm_g=None,
    replayssm_beta=None,
):
    """The ring mode and the per-step snapshot mode (sglang's default), as kda_chain_verify_gfx950
    calls them once sglang's own checks pass: each mode's op on the pools' storage (conv_state and
    the windows as sglang allocates them, [.., 3, dim]; the snapshot buffer's first T steps); the
    target's [1, seq_len, heads, head_v_dim] output. A call the target would refuse stays on
    sglang."""
    seq_len, heads = mixed_qkv.shape[0], num_v_heads
    snapshots = intermediate_states_buffer
    if (
        cache_ring == (snapshots is not None)
        or (
            snapshots is not None
            and (
                snapshots.dtype != torch.float32
                or snapshots.dim() != 5
                or snapshots.shape[1] < T
                or tuple(snapshots.shape[2:]) != (heads, head_v_dim, head_k_dim)
            )
        )
        or not use_qk_l2norm_in_kernel
        or num_q_heads != num_v_heads
        or head_k_dim != head_v_dim
        or a.numel() != seq_len * heads * head_k_dim
        or b.numel() != seq_len * heads
        or A_log.numel() != heads
        or dt_bias.numel() != heads * head_k_dim
    ):
        return FallbackReason.OUT_OF_CONTRACT
    arguments = {
        "mixed_qkv": mixed_qkv,
        "conv_weight": conv_weight,
        "conv_state": conv_state.transpose(-1, -2),
        "cache_indices": cache_indices,
        "conv_window": intermediate_conv_window.transpose(-1, -2),
        "window_indices": intermediate_state_indices,
        "a": a.reshape(seq_len, heads, head_k_dim),
        "b": b.reshape(seq_len, heads),
        "a_log": A_log.reshape(heads),
        "dt_bias": dt_bias.reshape(heads, head_k_dim),
        "ssm_state": ssm_states,
        **(
            {"state_snapshots": snapshots[:, :T]}
            if snapshots is not None
            else {
                "ring_v": replayssm_rawv,
                "ring_k": replayssm_rawk,
                "ring_g": replayssm_g,
                "ring_beta": replayssm_beta,
            }
        ),
        "scale": scale,
        **(
            {"lower_bound": lower_bound}
            if lower_bound is not None
            else {"softplus_beta": softplus_beta, "softplus_threshold": softplus_threshold}
        ),
    }
    op = kda_chain_verify_ring if snapshots is None else kda_chain_verify_snapshots
    # sglang's projections are often column ranges of a wider output (the split of its fused
    # in-proj). The ring op takes all three dense. The snapshot op takes the convolution input and
    # beta where they are, the convolution rows starting a 16-byte word (the kernels load 8
    # channels a word; sglang copies other rows too), and the gate's input dense. Ask the op with
    # dense stand-ins before copying.
    if snapshots is None:
        copied = [n for n in ("mixed_qkv", "a", "b") if not arguments[n].is_contiguous()]
    else:
        arguments["storage"] = "strided_rows"
        copied = [
            n for n, taken in (("mixed_qkv", _octet_rows(mixed_qkv)), ("b", b.stride(-1) == 1)) if not taken
        ]
        copied += [n for n in ("a",) if not arguments[n].is_contiguous()]
    if copied:
        reason = op.fallback_reason(
            **arguments
            | {n: torch.empty_like(arguments[n], memory_format=torch.contiguous_format) for n in copied}
        )
        if reason is not None:
            return reason
        arguments |= {n: arguments[n].contiguous() for n in copied}
    output = op(**arguments)
    if isinstance(output, FallbackReason):
        return output
    return output.view(1, seq_len, heads, head_v_dim)
