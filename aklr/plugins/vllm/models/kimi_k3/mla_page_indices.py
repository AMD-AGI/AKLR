# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's AITER MLA decode metadata without a fill of the whole flat page-index buffer every step.

Under full CUDA graphs vLLM's ``AiterMLAMetadataBuilder._build_decode`` (``v1/attention/backends/mla/rocm_aiter_mla.py``)
sets every entry of its persistent ``paged_kv_indices`` to -1, then ``_expand_page_indices_kernel`` writes the step's
flat page indices into its head: request r's at ``paged_kv_indptr[r]`` up to ``paged_kv_indptr[r + 1]``. vLLM #35765
("Avoid CPU sync in _build_decode") made that fill the whole buffer's: it had filled only the tail past the step's
pages, whose count the host then had to read back. The buffer holds max_num_seqs x max_model_len entries (each token
its own page), so on Kimi-K3's daily recipe (96 sequences of up to 1M tokens) a fill is 400 MB, about 57 us, and the
three AITER MLA builders of a step (the model's, the draft's) make it about 170 us a step.

Every reader of the buffer (the persistent asm decode, the gluon decode and verify) reads a request's entries only
inside its ``paged_kv_indptr`` range, and a full graph's padding requests have empty ranges: what the fill keeps is
that the buffer past the step's pages holds -1. The route keeps exactly that with fills of the buffer's head. The
builder's buffer becomes a view of itself (the same storage and shape, which the metadata, the kernels and a graph's
capture get as before) whose ``fill_(-1)`` sets the entries up to the larger of this step's bound and the last one's:
every entry past that is -1 already, the first fill being the whole buffer's. The step's bound is its requests times
(its longest sequence on this rank, ``max_seq_len`` as vLLM's build passes it, plus 1024): no request's kernel length
(its tokens on the rank, a padding or varlen row's max_qo_len) runs past it, so the expansion never writes past it.

The route takes Kimi-K3's builders only (its model type ``kimi_k3``); any other model's build is vLLM's own.
``AKLR_DISABLE=kimi_k3_vllm_mla_page_indices@1.0`` turns it off (the id names the route for that alone)."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID", "head_filled"]

_VERSIONS = ("0.35.0", "0.36.0")
_GROUP = "kimi_k3.mla_page_indices"
_MLA = "vllm.model_executor.layers.attention.mla_attention.MLACommonMetadataBuilder"
_AITER_MLA = "vllm.v1.attention.backends.mla.rocm_aiter_mla.AiterMLAMetadataBuilder"
# what AKLR_DISABLE names the route by
ROUTE_ID = "kimi_k3_vllm_mla_page_indices@1.0"
# tokens a request's kernel length may run past its longest sequence (max_qo_len, a verify of at most a few tokens)
_SLACK = 1024


def head_filled(buffer: torch.Tensor) -> torch.Tensor:
    """``buffer`` (1-D) as a view whose ``fill_(-1)`` sets entries 0 .. max(``bound``, the last fill's bound) - 1
    only, the first one every entry; its ``bound`` attribute, the entries the next expansion may write, is the
    caller's to set before each fill. Any other fill is the whole view's, and the next ``fill_(-1)`` too."""
    view = buffer.view(buffer.shape)
    view.bound = buffer.numel()
    view.clean_from = buffer.numel()  # entries from here on are -1: none before the first fill

    def fill_(value):
        if value != -1:
            view.clean_from = view.numel()  # no entry is -1 now: the next head fill is the whole view's
            return torch.Tensor.fill_(view, value)
        end = min(view.numel(), max(view.bound, view.clean_from))
        torch.Tensor.fill_(view[:end], -1)
        view.clean_from = min(view.bound, view.numel())
        return view

    view.fill_ = fill_
    return view


def _is_kimi_k3(builder) -> bool:
    """Whether ``builder`` builds for Kimi-K3: its model's config is ``kimi_k3`` (or, made from the language model
    alone, names a KimiK3 architecture)."""
    hf_config = getattr(getattr(builder.vllm_config, "model_config", None), "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    return getattr(hf_config, "model_type", None) == "kimi_k3" or any("KimiK3" in a for a in architectures)


@vllm_route(f"{_MLA}.build", f"{_AITER_MLA}._build_decode", versions=_VERSIONS, group=_GROUP)
def _build_decode(
    self,
    block_table_tensor,
    seq_lens_device,
    max_seq_len,
    query_start_loc_cpu,
    query_start_loc_device,
    num_decode_tokens,
    max_query_len,
    dcp_tot_seq_lens_device,
):
    """vLLM's own build, on a Kimi-K3 builder with its page-index buffer filled up to the step's bound; another
    model's builder is vLLM's."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    if not _is_kimi_k3(self):
        return FallbackReason.OUT_OF_CONTRACT
    indices = self.paged_kv_indices
    if not hasattr(indices, "clean_from"):
        indices = self.paged_kv_indices = head_filled(indices)
    indices.bound = seq_lens_device.shape[0] * (int(max_seq_len) + _SLACK)
    return original(_build_decode)(
        self,
        block_table_tensor,
        seq_lens_device,
        max_seq_len,
        query_start_loc_cpu,
        query_start_loc_device,
        num_decode_tokens,
        max_query_len,
        dcp_tot_seq_lens_device,
    )
