# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 launches for a KDA layer's prefill convolution on gfx950: ``causal_conv1d_fn`` into one tensor
of rows, then the three contiguous copies its KDA prefill kernel makes of the q, k and v columns."""

import weakref

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3SglKdaPrefillConvBaseline"]

# the sequences' lengths on the host, which sglang has beside the offsets: read back once per tensor
_LENGTHS: dict = {}


def _host_lengths(starts):
    """Keyed by the tensor object, not its version counter, which an inference tensor does not have."""
    held = _LENGTHS.get(id(starts))
    if held is None or held[0]() is not starts:
        offsets = starts.tolist()
        held = _LENGTHS[id(starts)] = (weakref.ref(starts), [b - a for a, b in zip(offsets, offsets[1:])])
    return held[1]


class KimiK3SglKdaPrefillConvBaseline(OpBaseline):
    def baseline(
        self,
        *,
        mixed_qkv,
        conv_weight,
        conv_state,
        cache_indices,
        query_start_loc,
        has_initial_state,
        storage="row_major",
        output=None,
    ):
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        tokens, dim = mixed_qkv.shape
        convolved = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            conv_weight,
            None,
            conv_state.transpose(-1, -2),
            query_start_loc,
            _host_lengths(query_start_loc),
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation="silu",
        ).transpose(0, 1)
        planes = mixed_qkv.new_empty(3, tokens, dim // 3) if output is None else output
        for plane, columns in zip(planes, convolved.split(dim // 3, dim=-1)):
            plane.copy_(columns)
        return planes
