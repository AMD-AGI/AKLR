# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.kda_prefill_conv.contract import KIMI_K3_SGL_KDA_PREFILL_CONV

__all__ = ["kimi_k3_sgl_kda_prefill_conv", "takes"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_MODULE = "sglang.srt.layers.attention.linear.kda_backend"


def _once(line: str) -> None:
    """Log each distinct line once per process."""
    if line not in _SEEN:
        _SEEN.add(line)
        _LOGGER.warning("aklr kda prefill convolution route %s", line)


@api(KIMI_K3_SGL_KDA_PREFILL_CONV)
def kimi_k3_sgl_kda_prefill_conv(
    mixed_qkv,
    conv_weight,
    conv_state,
    cache_indices,
    query_start_loc,
    has_initial_state,
    storage="row_major",
    output=None,
): ...


def takes(layer, forward_batch, mixed_qkv, conv_states, cache_indices, query_start_loc) -> str | None:
    """Why a call of ``_convolve_prefill`` stays sglang's, or None where the op serves it: three planes of one width
    that the kernel's 256-channel blocks divide, no bias, float32 taps, bf16 rows 16-byte aligned, the state pool as
    sglang hands it over (its transposed view), and no graph capture."""
    if getattr(layer, "bias", None) is not None:
        return "bias"
    if not (layer.q_dim == layer.k_dim == layer.v_dim and layer.q_dim % 256 == 0):
        return "plane widths"
    if mixed_qkv.dim() != 2 or mixed_qkv.shape[1] != 3 * layer.q_dim or mixed_qkv.dtype != torch.bfloat16:
        return "projection shape or dtype"
    rows = mixed_qkv.shape[0]
    if not rows or mixed_qkv.stride(1) != 1 or mixed_qkv.stride(0) % 8 or mixed_qkv.data_ptr() % 16:
        return "projection rows"
    weight = layer.conv_weights
    if (
        weight.dtype != torch.float32
        or tuple(weight.shape) != (mixed_qkv.shape[1], 4)
        or not weight.is_contiguous()
    ):
        return "weight"
    if cache_indices is None or forward_batch.extend_prefix_lens is None:
        return "no state lines"
    pool = conv_states.transpose(-1, -2)
    if pool.dtype != torch.bfloat16 or pool.shape[1:] != (3, mixed_qkv.shape[1]) or not pool.is_contiguous():
        return "state pool"
    sequences = cache_indices.numel()
    if query_start_loc.numel() != sequences + 1 or forward_batch.extend_prefix_lens.numel() != sequences:
        return "sequence tables"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "graph capture"
    return None


@sglang_route(f"{_MODULE}.KDAAttnBackend._convolve_prefill", versions=("1.0.0",))
def _convolve_prefill(self, layer, forward_batch, mixed_qkv, conv_states, cache_indices):
    """sglang's prefill convolution and the three copies its KDA kernel makes of the q, k and v columns, as one op
    writing the planes. Every other call is sglang's."""
    query_start_loc = self.forward_metadata.query_start_loc
    why = takes(layer, forward_batch, mixed_qkv, conv_states, cache_indices, query_start_loc)
    if why is not None:
        _once(f"falls back: {why}")
        return FallbackReason.OUT_OF_CONTRACT
    held = dict(
        mixed_qkv=mixed_qkv,
        conv_weight=layer.conv_weights,
        conv_state=conv_states.transpose(-1, -2),
        storage="row_major" if mixed_qkv.is_contiguous() else "strided_rows",
        # no input's shape carries qkv_dim alone, so the contract cannot allocate the planes itself
        output=mixed_qkv.new_empty((3, mixed_qkv.shape[0], layer.q_dim)),
    )
    # Converting the tables launches, so the op is first asked about unfilled ones of their shapes.
    prefix = forward_batch.extend_prefix_lens
    reason = kimi_k3_sgl_kda_prefill_conv.fallback_reason(
        **held,
        cache_indices=cache_indices.new_empty(cache_indices.shape, dtype=torch.int32),
        query_start_loc=query_start_loc.new_empty(query_start_loc.shape, dtype=torch.int32),
        has_initial_state=prefix.new_empty(prefix.shape, dtype=torch.bool),
    )
    if reason is not None:
        _once(f"falls back at {mixed_qkv.shape[0]} rows: {reason}")
        return reason
    planes = kimi_k3_sgl_kda_prefill_conv(
        **held,
        cache_indices=cache_indices.to(torch.int32).contiguous(),
        query_start_loc=query_start_loc.to(torch.int32).contiguous(),
        has_initial_state=(prefix > 0).contiguous(),
    )
    if isinstance(planes, FallbackReason):
        _once(f"falls back at {mixed_qkv.shape[0]} rows: {planes}")
        return planes
    _once(f"serves {mixed_qkv.shape[0]} rows of {cache_indices.numel()} sequences")
    return planes.unbind(0)
