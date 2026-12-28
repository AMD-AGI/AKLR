# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import Performance


class CausalConv1dSplitQkvBaseline(Baseline):
    """aiter's causal_conv1d_split_qkv_triton_tile_fn."""

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        k_dim: int,
        v_dim: int,
        cache_indices: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
        activation: str | None = "silu",
        pad_slot_id: int | None = -1,
        block_m: int = 64,
        block_n: int = 32,
        num_warps: int = 4,
        metadata: Any = None,
        preserve_input_dtype: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without aiter
        from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
            causal_conv1d_split_qkv_triton_tile_fn,
        )

        return causal_conv1d_split_qkv_triton_tile_fn(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            k_dim,
            v_dim,
            cache_indices,
            has_initial_state,
            activation,
            pad_slot_id,
            block_m,
            block_n,
            num_warps,
            metadata,
            preserve_input_dtype,
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with aiter's schedule made beforehand in metadata, where vLLM's calls find it too:
        making it reads query_start_loc on the CPU, which a CUDA graph cannot capture.
        """
        from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import _build_chunk_schedule

        tile = inputs["block_m"]
        total, sequences, chunks = _build_chunk_schedule(inputs["query_start_loc"], tile)
        schedule = {"tot": total, "batch_ptr": sequences, "token_chunk_offset_ptr": chunks}
        metadata = SimpleNamespace(nums_dict={tile: schedule})
        return super().profile(fn, inputs | {"metadata": metadata})
