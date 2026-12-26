# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.pluggable_layers.mrope_vit_setup.reference import grids_of


class VitMropeSetupBaseline(Baseline):
    """vLLM's VitMropeSetup.forward on [[grid_t, grid_h, grid_w]], the list the method was given."""

    def run(
        self,
        inv_freq_t: torch.Tensor,
        inv_freq_h: torch.Tensor,
        inv_freq_w: torch.Tensor,
        grid_t: int,
        grid_h: int,
        grid_w: int,
        spatial_merge_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer, forward = _vllm_vit_mrope_setup()
        grid_thw = [[grid_t, grid_h, grid_w]]
        return forward(layer, inv_freq_t, inv_freq_h, inv_freq_w, grid_thw, spatial_merge_size)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s written: the section columns of cos and sin, fp32, a token's pairs in each."""
        return {"GB/s": _written(inputs, inputs["grid_t"] * inputs["grid_h"] * inputs["grid_w"]) / ms / 1e6}


class VitMropeSetupGridsBaseline(Baseline):
    """vLLM's VitMropeSetup.forward on the list of grids grid_thw writes."""

    def run(
        self,
        inv_freq_t: torch.Tensor,
        inv_freq_h: torch.Tensor,
        inv_freq_w: torch.Tensor,
        grid_thw: str,
        spatial_merge_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer, forward = _vllm_vit_mrope_setup()
        return forward(layer, inv_freq_t, inv_freq_h, inv_freq_w, grids_of(grid_thw), spatial_merge_size)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s written: the section columns of cos and sin, fp32, a token's pairs in each."""
        tokens = sum(t * h * w for t, h, w in grids_of(inputs["grid_thw"]))
        return {"GB/s": _written(inputs, tokens) / ms / 1e6}


def _written(inputs: dict[str, Any], tokens: int) -> int:
    """Bytes vLLM writes: each token's pairs, in one plane each, of cos and of sin, fp32."""
    pairs = inputs["inv_freq_t"].numel() + inputs["inv_freq_h"].numel() + inputs["inv_freq_w"].numel()
    return 2 * tokens * pairs * 4


@functools.cache
def _vllm_vit_mrope_setup() -> tuple[Any, Any]:
    """An object of vLLM's VitMropeSetup, which holds nothing, and vLLM's forward of the class, which runs
    vLLM's own code also where AKLR's plugin has vLLM build its subclass. Built once.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.rotary_embedding.mrope_vit_setup import VitMropeSetup

    return VitMropeSetup(), VitMropeSetup.forward
