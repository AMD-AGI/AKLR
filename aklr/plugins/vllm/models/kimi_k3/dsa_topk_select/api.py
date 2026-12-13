# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA top-k select's api and its vLLM route.

vLLM 0.35.0's DCP merge of the indexer's top-k (``_merge_dcp_topk_global``) packs each rank's candidates, all-gathers
them and selects each row's global top-k with ``select_dcp_candidates``: torch's top-k of the int64 keys (a
multi-block radix select, about 1.6 ms a call of a 6144-row prefill chunk under Kimi-K3.1-Pro's 8K/1K recipe) and a
decode launch. The route takes the selection to the op; the packing and the all-gather stay vLLM's."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_select.contract import KIMI_K3_VLLM_DSA_TOPK_SELECT

__all__ = ["kimi_k3_vllm_dsa_topk_select"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()


@api(KIMI_K3_VLLM_DSA_TOPK_SELECT)
def kimi_k3_vllm_dsa_topk_select(gathered, dcp_size=8, topk=2048, ids=None): ...


def _once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr DSA top-k select route: %s", message)


@vllm_route(
    "vllm.model_executor.layers.sparse_attn_indexer._merge_dcp_topk_global",
    "vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm.select_dcp_candidates",
    versions=("0.35.0",),
)
def _select_dcp_candidates(gathered, out):
    """vLLM's selection of each row's global top-k ids from the gathered keys [rows, world * topk] into out
    [rows, topk], written in place; returns None, as vLLM's does. A call the contract does not state stays vLLM's."""
    if (
        gathered.dim() != 2
        or out.dim() != 2
        or gathered.dtype != torch.int64
        or out.dtype != torch.int32
        or gathered.shape[0] != out.shape[0]
        or out.shape[0] == 0
        or not gathered.is_contiguous()
        or not out.is_contiguous()
        or gathered.shape[1] % out.shape[1]
    ):
        _once(f"out of contract: gathered {tuple(gathered.shape)} {gathered.dtype}, out {tuple(out.shape)}/"
              f"{out.stride()} {out.dtype}")  # fmt: skip
        return FallbackReason.OUT_OF_CONTRACT
    topk = out.shape[1]
    result = kimi_k3_vllm_dsa_topk_select(gathered, dcp_size=gathered.shape[1] // topk, topk=topk, ids=out)
    if isinstance(result, FallbackReason):
        _once(f"{result.value}: {out.shape[0]} rows")
        return result
    _once(f"serves: {gathered.shape[1]} candidates a row")
    return None
