# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend

from aklr.core.runtime import select
from aklr.plugins.sglang.layers import sgl_layer
from aklr.plugins.sglang.layers.attention.linear.kda_backend.operator import KdaConvolvePrefill


@sgl_layer(target="sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend", version="==1.0.0")
class AklrKDAAttnBackend(KDAAttnBackend):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's backend of Kimi Delta Attention with a prefill's convolution by AKLR: the kernel picked for
    the call, else sglang's own.
    """

    def _convolve_prefill(
        self,
        layer: Any,
        forward_batch: Any,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        call = {
            "mixed_qkv": mixed_qkv,
            "conv_states": conv_states,
            "cache_indices": cache_indices,
            "conv_weights": layer.conv_weights,
            "query_start_loc": self.forward_metadata.query_start_loc,
            "extend_prefix_lens": forward_batch.extend_prefix_lens,
        }
        takes = layer.bias is None and layer.q_dim == layer.k_dim == layer.v_dim
        choice = select(KdaConvolvePrefill, (), call) if takes else None
        if choice is None:
            return super()._convolve_prefill(layer, forward_batch, mixed_qkv, conv_states, cache_indices)
        return choice.run(**call)
