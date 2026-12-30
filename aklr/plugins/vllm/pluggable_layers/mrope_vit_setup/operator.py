# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import re
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.mrope_vit_setup.baseline import (
    VitMropeSetupBaseline,
    VitMropeSetupGridsBaseline,
)
from aklr.plugins.vllm.pluggable_layers.mrope_vit_setup.initializer import VitMropeSetupInitializer
from aklr.plugins.vllm.pluggable_layers.mrope_vit_setup.reference import (
    INV_FREQS,
    VitMropeSetupGridsReference,
    VitMropeSetupReference,
    grids_of,
)

t_pairs = Axis(
    name="t_pairs", description="inverse frequencies of the temporal axis: its rotary channels / 2"
)
h_pairs = Axis(name="h_pairs", description="inverse frequencies of the height axis: its rotary channels / 2")
w_pairs = Axis(name="w_pairs", description="inverse frequencies of the width axis: its rotary channels / 2")
planes = Axis(name="planes", description="3: the temporal, height and width planes, in that order")
tokens = Axis(name="tokens", description="patches of the grids, grid after grid: t * h * w of each")
pairs = Axis(name="pairs", description="t_pairs + h_pairs + w_pairs: a head's rotary channels / 2")


class VitMropeSetup(Operator):
    """vLLM's VitMropeSetup.forward on one grid: the cos and sin planes of a vision tower's 3D RoPE."""

    name = "vllm.vit_mrope_setup@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "cos and sin: the (3, tokens, pairs) planes triton_mrope reads, as vLLM's"
            " VitMropeSetup.forward builds them for one grid of grid_t frames of grid_h x grid_w"
            " patches. Token n's temporal position is its frame, its height and width positions its"
            " patch's row and column, a grid's tokens frame after frame, within a frame"
            " spatial_merge_size x spatial_merge_size block after block, row-major, and within a block"
            " row-major. Plane 0 holds in its first t_pairs columns cos and sin of the temporal"
            " position times inv_freq_t, plane 1 in the next h_pairs the height position times"
            " inv_freq_h, plane 2 in the last w_pairs the width position times inv_freq_w, computed in"
            " fp32 by vLLM. Every other column is left as torch.empty made it, not written:"
            " triton_mrope reads only the sections. The method's grid_thw, [[grid_t, grid_h, grid_w]],"
            " is passed an element at a time. A call of several grids is"
            " vllm.vit_mrope_setup_grids@1's, one of none vLLM's forward's"
        ),
        inputs={
            "inv_freq_t": Tensor(
                shape=(t_pairs,),
                dtypes=(torch.float32,),
                description="the temporal axis's inverse frequencies",
            ),
            "inv_freq_h": Tensor(
                shape=(h_pairs,), dtypes=(torch.float32,), description="the height axis's inverse frequencies"
            ),
            "inv_freq_w": Tensor(
                shape=(w_pairs,), dtypes=(torch.float32,), description="the width axis's inverse frequencies"
            ),
            "grid_t": Scalar(type=int, description="grid_thw[0][0]: the grid's frames"),
            "grid_h": Scalar(type=int, description="grid_thw[0][1]: the grid's rows of patches"),
            "grid_w": Scalar(type=int, description="grid_thw[0][2]: the grid's columns of patches"),
            "spatial_merge_size": Scalar(
                type=int, description="spatial_merge_size: the side of a block of patches merged into one"
            ),
        },
        outputs={
            "cos": Tensor(
                shape=(planes, tokens, pairs),
                dtypes=(torch.float32,),
                description="cos of the angles, in the sections",
                mutable=True,
            ),
            "sin": Tensor(
                shape=(planes, tokens, pairs),
                dtypes=(torch.float32,),
                description="sin of the angles, in the sections",
                mutable=True,
            ),
        },
    )

    reference = VitMropeSetupReference
    baseline = VitMropeSetupBaseline
    initializer = VitMropeSetupInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and a grid of whole merge blocks, a frame at least."""
        if not super().supports(call):
            return False
        grid = (call["grid_t"], call["grid_h"], call["grid_w"])
        return _merges(grid, call["spatial_merge_size"]) and _one_device(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """cos and sin of the grid's t * h * w tokens: no input has that axis or pairs."""
        return _outputs(call, call["grid_t"] * call["grid_h"] * call["grid_w"])


class VitMropeSetupGrids(Operator):
    """vLLM's VitMropeSetup.forward on several grids: the cos and sin planes of a vision tower's 3D RoPE."""

    name = "vllm.vit_mrope_setup_grids@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "cos and sin: the (3, tokens, pairs) planes triton_mrope reads, as vLLM's"
            " VitMropeSetup.forward builds them for the grids of grid_thw, each grid's tokens after"
            " the one's before and its positions from 0. Token n's temporal position is its frame, its"
            " height and width positions its patch's row and column, a grid's tokens frame after"
            " frame, within a frame spatial_merge_size x spatial_merge_size block after block,"
            " row-major, and within a block row-major. Plane 0 holds in its first t_pairs columns cos"
            " and sin of the temporal position times inv_freq_t, plane 1 in the next h_pairs the"
            " height position times inv_freq_h, plane 2 in the last w_pairs the width position times"
            " inv_freq_w, computed in fp32 by vLLM. Every other column is left as torch.empty made it,"
            " not written: triton_mrope reads only the sections. grid_thw is the method's list of [t,"
            " h, w] grids as text, grids joined by ';', a grid's sizes by ',': [[4, 48, 48], [2, 48,"
            " 48]] is '4,48,48;2,48,48'. AKLR passes this operator calls of two grids or more"
        ),
        inputs={
            "inv_freq_t": Tensor(
                shape=(t_pairs,),
                dtypes=(torch.float32,),
                description="the temporal axis's inverse frequencies",
            ),
            "inv_freq_h": Tensor(
                shape=(h_pairs,), dtypes=(torch.float32,), description="the height axis's inverse frequencies"
            ),
            "inv_freq_w": Tensor(
                shape=(w_pairs,), dtypes=(torch.float32,), description="the width axis's inverse frequencies"
            ),
            "grid_thw": Scalar(type=str, description="grid_thw: the grids, as text"),
            "spatial_merge_size": Scalar(
                type=int, description="spatial_merge_size: the side of a block of patches merged into one"
            ),
        },
        outputs={
            "cos": Tensor(
                shape=(planes, tokens, pairs),
                dtypes=(torch.float32,),
                description="cos of the angles, in the sections",
                mutable=True,
            ),
            "sin": Tensor(
                shape=(planes, tokens, pairs),
                dtypes=(torch.float32,),
                description="sin of the angles, in the sections",
                mutable=True,
            ),
        },
    )

    reference = VitMropeSetupGridsReference
    baseline = VitMropeSetupGridsBaseline
    initializer = VitMropeSetupInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and grids written as the definition says."""
        written = r"\d+,\d+,\d+(;\d+,\d+,\d+)*"  # as 4,48,48;2,48,48
        if not super().supports(call) or not re.fullmatch(written, call["grid_thw"]):
            return False
        merge = call["spatial_merge_size"]
        return all(_merges(grid, merge) for grid in grids_of(call["grid_thw"])) and _one_device(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """cos and sin of the grids' tokens: no input has that axis or pairs."""
        return _outputs(call, sum(t * h * w for t, h, w in grids_of(call["grid_thw"])))


def _merges(grid: tuple[int, ...] | list[int], merge: int) -> bool:
    """Whether a [t, h, w] grid is a frame at least of whole merge x merge blocks."""
    t, h, w = grid
    return merge >= 1 and t >= 1 and h >= merge and w >= merge and h % merge == 0 and w % merge == 0


def _one_device(call: dict[str, Any]) -> bool:
    """Whether the three inverse frequencies are on one device, where vLLM writes the planes."""
    return len({call[name].device for name in INV_FREQS}) == 1


def _outputs(call: dict[str, Any], tokens: int) -> dict[str, torch.Tensor]:
    """cos and sin as meta tensors: (3, tokens, pairs), fp32."""
    shape = (3, tokens, sum(call[name].numel() for name in INV_FREQS))
    return {name: torch.empty(shape, dtype=torch.float32, device="meta") for name in ("cos", "sin")}
