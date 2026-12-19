# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts renumbered at load, a route with no op behind it (D27's placement without added memory).

Ergo's MoE layers run expert-parallel on 8 ranks, rank r holding experts 32r..32r+31; a decode step's all-reduce at
each layer's FFN boundary waits for the rank whose experts kernel read the most of its experts that step. The
checkpoint's numbering puts experts that are often called together on one rank. This route gives each layer's 256
experts the numbers of the served placement's ``NEW_OF_OLD`` (``table``) as vLLM loads them (``ErgoMoE.load_weights``): the
router's gate rows and bias and every per-expert tensor (the stacked MXFP4 up / down projections and their scales,
the experts' output norm scales) are permuted alike along the expert dimension, so that the gate's column n is the
expert that rank n // 32 holds as its expert n % 32. vLLM's expert map, amd_kernels and AKLR's experts ops see the
contiguous numbering they always do; nothing changes at run time.

The layer computes the same function: a token's top-8 are the same experts (renumbered), with the same weights in
the same slot order, but where two routes tie for the eighth place (their biased scores equal) the expert numbers
break the tie and may pick the other one, and each rank's bf16 partial sums another set of experts, so the output
rounds differently from the checkpoint's numbering (as another EP size would); it is not the same bits.

The table must be whole (each layer a permutation of the 256 experts) and its content must hash to ``LAYERS_MD5``,
else no layer is renumbered; a layer the table has no entry for keeps the checkpoint's numbering (layers are
independent). Every rank decides alike, from the same table and the layer's own modules. The router's tensors are
permuted whole (they are replicated); a stacked expert tensor gets only the rows of the rank's own experts gathered
into an uninitialized [256, ...] tensor of its shape: vLLM's loader (RoutedExperts.load_weights on a fused tensor)
unbinds it into per-expert views and copies the rank's own alone, so a 4.3 GB MXFP4 projection costs the rank's
32 rows (and no more, the other rows' pages never touched). A model with redundant experts (EPLB) or another expert
count stays vLLM's.
``AKLR_DISABLE=ergo_expert_relabel@1.0`` turns the route off."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Iterable, Iterator

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

# the served placement (D27, Kyle's 12-19 23:30): 0.75 of the decode call rates and 0.25 of the prefill route shares,
# so that prefill steps' routes are even too; expert_relabel_table (decode call rates alone) is kept on file
from aklr.plugins.vllm.models.ergo import expert_relabel_table_blend075 as table

__all__ = ["PER_EXPERT", "ROUTE_ID", "old_of_new", "whole"]

ROUTE_ID = "ergo_expert_relabel@1.0"
_MOE = "vllm.models.ergo.amd.moe.ErgoMoE"
_LOADER = "vllm.model_executor.models.utils.AutoWeightsLoader._load_module"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
_EXPERTS = 256
# the names ErgoMoE.load_weights is handed (the checkpoint's, mapped and with the gate transposed) whose first
# dimension is the experts'
PER_EXPERT = (
    "gate.weight",
    "router_bias",
    "up_proj",
    "up_proj_scale",
    "down_proj",
    "down_proj_scale",
    "experts.routed_experts.expert_output_norm_scale",
)
# the stacked per-expert tensors RoutedExperts.load_weights takes (ErgoMoE.load_weights hands it these names)
_STACKED = ("up_proj", "down_proj")
_LOGGER = logging.getLogger(__name__)


def whole(placement) -> dict[int, torch.Tensor] | None:
    """A placement module's old_of_new for each MoE layer (the checkpoint's expert at each new number), or None for
    one that is not whole."""
    layers = {k: list(v) for k, v in placement.NEW_OF_OLD.items()}
    canon = json.dumps({str(k): layers[k] for k in sorted(layers)}, separators=(",", ":")).encode()
    if hashlib.md5(canon).hexdigest() != placement.LAYERS_MD5:
        return None
    if any(sorted(v) != list(range(_EXPERTS)) for v in layers.values()):
        return None
    out = {}
    for layer, new_of_old in layers.items():
        inverse = torch.empty(_EXPERTS, dtype=torch.long)
        inverse[torch.tensor(new_of_old)] = torch.arange(_EXPERTS)
        out[layer] = inverse
    return out


@functools.cache
def _table() -> dict[int, torch.Tensor] | None:
    return whole(table)


def old_of_new(layer: int) -> torch.Tensor | None:
    """The checkpoint's expert number at each new number of MoE decoder layer ``layer``, or None."""
    t = _table()
    return None if t is None else t.get(layer)


def _layer_index(moe) -> int | None:
    prefix = getattr(getattr(moe, "gate", None), "prefix", "")
    parts = prefix.split(".")
    if "layers" not in parts:
        return None
    i = parts.index("layers") + 1
    return int(parts[i]) if i < len(parts) and parts[i].isdecimal() else None


def _local_new_ids(moe) -> torch.Tensor | None:
    """The new numbers of the experts this rank holds (vLLM's expert map: -1 where another rank's), or None where it
    holds every one."""
    expert_map = getattr(getattr(getattr(moe, "experts", None), "routed_experts", None), "_expert_map", None)
    return None if expert_map is None else torch.nonzero(expert_map.cpu() >= 0).flatten()


def _relabeled(
    weights: Iterable[tuple[str, torch.Tensor]], order: torch.Tensor, local: torch.Tensor | None
) -> Iterator[tuple[str, torch.Tensor]]:
    for name, weight in weights:
        if name in PER_EXPERT:
            if weight.shape[0] != _EXPERTS:
                raise RuntimeError(f"aklr {ROUTE_ID}: {name} has {weight.shape[0]} experts, not {_EXPERTS}")
            if local is None or not name.startswith(_STACKED):
                weight = weight.index_select(0, order)
            else:
                # the rank's experts only: vLLM's loader reads no other row of a stacked tensor
                gathered = torch.empty_like(weight)
                gathered[local] = weight.index_select(0, order[local])
                weight = gathered
        yield name, weight


@vllm_route(_LOADER, f"{_MOE}.load_weights", versions=(_ERGO_NIGHTLY,))
def _load_weights(self, weights):
    """vLLM's ErgoMoE.load_weights on the layer's weights renumbered by the table."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.OUT_OF_CONTRACT
    if getattr(self, "n_redundant_experts", 0) or getattr(self, "n_physical_experts", _EXPERTS) != _EXPERTS:
        return FallbackReason.OUT_OF_CONTRACT
    if _table() is None:
        _LOGGER.warning(
            "aklr %s: the placement table is not whole; every layer keeps the checkpoint's numbering",
            ROUTE_ID,
        )
        return FallbackReason.OUT_OF_CONTRACT
    layer = _layer_index(self)
    order = None if layer is None else old_of_new(layer)
    if order is None:
        # a layer is renumbered or not on its own: every rank decides it alike
        return FallbackReason.OUT_OF_CONTRACT
    if layer == min(table.NEW_OF_OLD):
        _LOGGER.warning(
            "aklr %s: %d MoE layers renumbered (table %s, layers md5 %s)",
            ROUTE_ID,
            len(table.NEW_OF_OLD),
            table.SOURCE_MD5[:8],
            table.LAYERS_MD5[:8],
        )
    return original(_load_weights)(self, _relabeled(weights, order, _local_new_ids(self)))
