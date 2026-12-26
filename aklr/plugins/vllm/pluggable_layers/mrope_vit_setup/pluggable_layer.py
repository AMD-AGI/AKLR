# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.rotary_embedding.mrope_vit_setup import VitMropeSetup

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.mrope_vit_setup import operator
from aklr.plugins.vllm.pluggable_layers.mrope_vit_setup.reference import grids_of


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.rotary_embedding.mrope_vit_setup.VitMropeSetup", version="==0.35.0"
)
class AklrVitMropeSetup(VitMropeSetup):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's VitMropeSetup with its forward served by AKLR: the kernel picked for a call, else vLLM's own.

    grid_thw is host metadata of any length. One grid is passed as three scalars, several as text, each
    rebuilt into the list vLLM's forward takes where no kernel is picked. An empty grid_thw goes to vLLM's
    forward directly.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward = super().forward
        self._dispatch_grid = dispatcher(
            operator.VitMropeSetup,
            fallback=lambda inv_freq_t, inv_freq_h, inv_freq_w, grid_t, grid_h, grid_w, spatial_merge_size: (
                forward(inv_freq_t, inv_freq_h, inv_freq_w, [[grid_t, grid_h, grid_w]], spatial_merge_size)
            ),
        )
        self._dispatch_grids = dispatcher(
            operator.VitMropeSetupGrids,
            fallback=lambda inv_freq_t, inv_freq_h, inv_freq_w, grid_thw, spatial_merge_size: forward(
                inv_freq_t, inv_freq_h, inv_freq_w, grids_of(grid_thw), spatial_merge_size
            ),
        )

    def forward(
        self,
        inv_freq_t: torch.Tensor,
        inv_freq_h: torch.Tensor,
        inv_freq_w: torch.Tensor,
        grid_thw: list[list[int]],
        spatial_merge_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(grid_thw) == 1:
            [(grid_t, grid_h, grid_w)] = grid_thw
            return self._dispatch_grid(
                inv_freq_t, inv_freq_h, inv_freq_w, grid_t, grid_h, grid_w, spatial_merge_size
            )
        if len(grid_thw) > 1:
            # the text grids_of reads back; int() as vLLM's own int32 copy of the grids takes them
            text = ";".join(f"{int(t)},{int(h)},{int(w)}" for t, h, w in grid_thw)
            return self._dispatch_grids(inv_freq_t, inv_freq_h, inv_freq_w, text, spatial_merge_size)
        return super().forward(inv_freq_t, inv_freq_h, inv_freq_w, grid_thw, spatial_merge_size)
