# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_sgl_kda_prefill_conv from its arithmetic, a sequence at a time."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3SglKdaPrefillConvReference"]


class KimiK3SglKdaPrefillConvReference(OpReference):
    def reference(
        self, *, mixed_qkv, conv_weight, conv_state, cache_indices, query_start_loc, has_initial_state, **_
    ):
        """The planes and the state pool after the call. A reference writes no tensor of the call."""
        x = mixed_qkv.contiguous()
        tokens, dim = x.shape
        weight = conv_weight.float()
        convolved = x.new_zeros(tokens, dim)
        state = conv_state.clone()
        starts, lines, resumed = query_start_loc.tolist(), cache_indices.tolist(), has_initial_state.tolist()
        for s, line in enumerate(lines):
            if line < 0:
                continue
            first, end = starts[s], starts[s + 1]
            prior = conv_state[line] if resumed[s] else torch.zeros_like(conv_state[line])
            window = torch.cat([prior, x[first:end]])
            values = window.float()
            total = torch.zeros(end - first, dim, dtype=torch.float32, device=x.device)
            for tap in range(4):
                total = total + values[tap : tap + end - first] * weight[:, tap]
            convolved[first:end] = (total / (1 + torch.exp(-total))).to(x.dtype)
            state[line] = window[-3:]
        planes = convolved.reshape(tokens, 3, dim // 3).transpose(0, 1).contiguous()
        return {"output": planes, "conv_state": state}
