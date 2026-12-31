# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import itertools

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, EqualCriterion


class KdaConvolvePrefillReference(Reference):
    """A sequence after another: its state, then its tokens, each window's products summed in fp32 and rounded
    to bf16 once, after silu.
    """

    criteria = {
        **{name: {torch.bfloat16: BF16_TOLERANCE} for name in ("q", "k", "v")},
        "conv_states": {torch.bfloat16: EqualCriterion()},  # inputs, handed on as they are
    }

    def run(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        conv_weights: torch.Tensor,
        query_start_loc: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        taps = conv_weights.shape[1]
        out = torch.zeros_like(mixed_qkv)
        for i, (start, end) in enumerate(itertools.pairwise(query_start_loc.tolist())):
            state = conv_states[int(cache_indices[i])]
            before = state.T if extend_prefix_lens[i] > 0 else torch.zeros_like(state.T)
            inputs = torch.cat((before, mixed_qkv[start:end]))
            windows = inputs.float().unfold(0, taps, 1)  # [the sequence's tokens, conv_dim, taps]
            out[start:end] = torch.nn.functional.silu((windows * conv_weights).sum(-1)).to(out.dtype)
            state.copy_(inputs[1 - taps :].T)
        return out.chunk(3, dim=1)
