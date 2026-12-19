# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft's context K / V on AKLR's op ``ergo_draft_context_kv@1.0``.

Each draft step stores the step's target hidden states as the draft's context (``DFlashSpeculator``
``_precompute_context_kv``, inside the draft's FULL graph at decode): ``DFlashQwen3Model``
``precompute_and_store_context_kv`` RMS-norms the rows, projects them through every layer's K / V rows stacked in one
weight (``_fused_kv_weight``) and writes each layer's normed, rotated K and its V into the layer's cache. On Ergo's
AMD path that is three launches: vLLM's ``rms_norm``, the GEMM (hipBLASLt) and amd_kernels'
``kv_norm_rope_insert_multilayer`` (route ``ergo_draft_context_store``). The op does it in two (its GEMM takes the
norm's weight in its A path, its second launch the rows' rstd, the K norms, RoPE and the inserts).

The route takes a call where vLLM's own fused path would run (bf16 states, the fused weight with no bias, every
layer one KV head of 128 with NeoX RoPE over the whole head, bf16 caches of the same shape and no V scale, one slot
mapping for every layer) at a row count the op's committed schemas serve; anything else, and any call the dispatcher
declines, is vLLM's. Each rank writes its own caches and nothing crosses ranks, so a rank's choice needs no other's.
``AKLR_DISABLE=ergo_draft_context_kv@1.0`` turns it off."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.draft_context_kv import api
from aklr.plugins.vllm.models.ergo.draft_context_kv.contract import CACHES
from aklr.plugins.vllm.models.ergo.draft_context_kv.reference import LAYERS

__all__ = ["HIDDEN"]

_DFLASH = "vllm.model_executor.models.qwen3_dflash"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
HIDDEN = 8192
_HEAD_DIM = 128
# the bf16 copy of the RoPE table, made once a model (as amd_kernels' context store makes its own)
_COS_SIN = "_aklr_context_cos_sin"


def _slots(context_slot_mapping):
    """The one slot mapping every layer shares, else None (a dummy run, or layers in groups of their own).

    The speculator hands a draft whose model names its KV cache layers (DFlashQwen3ForCausalLM does) one slice of its
    group's row a layer, a new tensor each: the layers share a mapping where every slice is the same memory (the same
    data pointer, shape, strides, dtype and device), as vLLM's own shared_slot_mapping (models/common/ops/
    draft_context_kv.py) tells it by data pointer and shape."""
    if isinstance(context_slot_mapping, torch.Tensor):
        return context_slot_mapping
    if isinstance(context_slot_mapping, (list, tuple)) and context_slot_mapping:
        first = context_slot_mapping[0]
        if isinstance(first, torch.Tensor) and all(
            isinstance(s, torch.Tensor)
            and s.data_ptr() == first.data_ptr()
            and s.shape == first.shape
            and s.stride() == first.stride()
            and s.dtype == first.dtype
            and s.device == first.device
            for s in context_slot_mapping
        ):
            return first
    return None


@vllm_route(
    f"{_DFLASH}.DFlashQwen3ForCausalLM.precompute_and_store_context_kv",
    f"{_DFLASH}.DFlashQwen3Model.precompute_and_store_context_kv",
    versions=(_ERGO_NIGHTLY,),
)
def _precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
    """The context rows' K / V of every layer through ``ergo_draft_context_kv``, where vLLM's fused path would run."""
    slots = _slots(context_slot_mapping)
    if slots is None:
        return FallbackReason.NO_WORKLOAD
    weight = getattr(self, "_fused_kv_weight", None)
    layers = getattr(self, "_attn_layers", None) or []
    caches = [getattr(a, "kv_cache", None) for a in layers]
    if (
        context_states.dtype != torch.bfloat16
        or context_states.dim() != 2
        or context_states.shape[1] != HIDDEN
        or weight is None
        or getattr(self, "_fused_kv_bias", None) is not None
        or len(layers) != LAYERS
        or self._num_kv_heads != 1
        or self._head_dim != _HEAD_DIM
        or self._rope_head_size != _HEAD_DIM
        or not self._rope_is_neox
        or getattr(self.layers[0].self_attn, "v_scale", None) is not None
        or any(
            not isinstance(c, torch.Tensor)
            or c.dtype != torch.bfloat16
            or c.dim() != 4
            or c.shape[1] != 1
            or c.shape[3] != 2 * _HEAD_DIM
            or not c.is_contiguous()
            or c.shape != caches[0].shape
            for c in caches
        )
        or context_positions.dtype != torch.int64
        or slots.dtype != torch.int64
    ):
        return FallbackReason.OUT_OF_CONTRACT
    n = context_states.shape[0]
    cos_sin = getattr(self, _COS_SIN, None)
    if cos_sin is None:
        cos_sin = self._rope_cos_sin_cache.to(torch.bfloat16).contiguous()
        setattr(self, _COS_SIN, cos_sin)
    kv = torch.empty((n, weight.shape[0]), dtype=torch.bfloat16, device=context_states.device)
    out = api.ergo_draft_context_kv(
        context_states,
        self._hidden_norm_weight,
        weight,
        self._k_norm_weights,
        cos_sin,
        context_positions[:n],
        slots[:n],
        **dict(zip(CACHES, caches)),
        eps=float(self._rms_norm_eps),
        kv=kv,
    )
    if isinstance(out, FallbackReason):
        return out
    return None
