# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's KDA attention metadata of a speculative-decode step, staged by one launch.

vLLM builds a KDA group's metadata in ``KimiK3ROCmKDAMetadataBuilder.build`` (``models/kimi_k3/amd/kda_metadata.py``),
which calls ``GDNAttentionMetadataBuilder.build`` (``v1/attention/backends/gdn_attn.py``): three groups, so three
calls a step. On a step of speculative decodes alone under a full CUDA graph that build stages five buffers the
graph reads, with nine launches (a Triton gather, the mask's host-to-device copy, two torch ops, five device copies;
a fill more per buffer with padding rows). This module's one route takes that call: where the batch is such a step
(``staged_build``'s conditions, those of vLLM's own ``_build_spec_decode_fused``), ``kimi_k3_kda_spec_meta`` writes
the five buffers in one launch and the route returns the metadata vLLM's build returns for the batch, its tensors
the same views of the builder's buffers. Any other batch (a prefill or a plain decode among the rows, a batch not
staged, another cache mode, operands the contract does not state) is vLLM's own build, untouched, and so is a batch
the op declines. A build for a graph capture is the same call on the capture's dummy batch: it stages the same
buffers and returns the same views, which is all a capture records of it.

Each worker's log says what the route does, at warning level, each line once: ``aklr KDA metadata route serves:
first at <rows> rows`` at the first step of that many decode rows; ``... stands aside: <why>, first at <rows>
rows`` for each distinct reason a call went back to vLLM."""

from __future__ import annotations

import importlib
import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta.contract import KIMI_K3_KDA_SPEC_META

__all__ = ["kimi_k3_kda_spec_meta", "staged_build"]

_LOGGER = logging.getLogger(__name__)
# what the route has said in this process: each line once
_SEEN: set[str] = set()
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
_GDN = "vllm.v1.attention.backends.gdn_attn"


@api(KIMI_K3_KDA_SPEC_META)
def kimi_k3_kda_spec_meta(
    block_table,
    seq_lens,
    query_start_loc,
    num_accepted_tokens,
    staged_state_indices,
    staged_sequence_masks,
    staged_token_indx,
    staged_query_start_loc,
    staged_num_accepted_tokens,
    block_size=1,
): ...


def _said(line: str, key: str | None = None) -> None:
    """One line of the route's in this worker's log, at warning level (it shows at any vLLM log level), once."""
    if (key or line) not in _SEEN:
        _SEEN.add(key or line)
        _LOGGER.warning("aklr KDA metadata route %s", line)


def _stands_aside(
    why: str, rows: int, reason: FallbackReason = FallbackReason.OUT_OF_CONTRACT
) -> FallbackReason:
    _said(f"stands aside: {why}, first at {rows} rows", key=why)
    return reason


def _int32_rows(tensor, rows: int, dims: int = 1) -> bool:
    """Whether ``tensor`` holds ``rows`` dense int32 rows of ``dims`` dimensions."""
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.int32
        and tensor.dim() == dims
        and tensor.shape[0] >= rows
        and tensor.stride(-1) == 1
    )


def stage_spec_decode(builder, num_spec_decodes: int, num_spec_decode_tokens: int) -> bool:
    """vLLM's staging of ``num_spec_decodes`` speculative decodes (``num_spec_decode_tokens`` tokens) into its GDN
    metadata builder's buffers for a full CUDA graph (the Kimi-K3.1 image's ``_stage_spec_decode``, called here
    alone): False where vLLM does not stage the batch."""
    return bool(builder._stage_spec_decode(0, 0, num_spec_decodes, num_spec_decode_tokens))


def adaptive_verification(builder) -> bool:
    """Whether the Kimi-K3.1 image's GDN metadata builder verifies adaptively (its ``_adaptive_verification``, read
    here alone): its speculative rows then have no one length."""
    return bool(builder._adaptive_verification)


def staged_build(builder, common_attn_metadata, num_accepted_tokens, num_decode_draft_tokens_cpu):
    """vLLM's ``GDNAttentionMetadataBuilder.build`` of a batch of speculative decodes staged for a full CUDA graph:
    ``builder``'s five buffers written by ``kimi_k3_kda_spec_meta`` and the ``GDNAttentionMetadata`` vLLM returns for
    the batch; a ``FallbackReason`` for any other batch, with nothing written.

    The conditions are host-side, from the CPU tensors vLLM's build decides with (no device read): spec decode on,
    the draft counts and accepted counts given, the "align" Mamba cache mode with no precomputed aligned indices,
    at least one speculative row, the speculative rows the batch's leading rows and every other row without
    tokens (so vLLM's build counts no prefill and no plain decode), the batch and its tokens within the graph's
    buffers and staged (vLLM's ``_stage_spec_decode``), a window of state blocks as wide as the slots, and the
    operands as the op's contract states them (dense int32 rows on one device, outside a graph capture's
    stream)."""
    m = common_attn_metadata
    query_start_loc_cpu = m.query_start_loc_cpu
    rows = int(query_start_loc_cpu[-1])
    if not builder.use_spec_decode or num_decode_draft_tokens_cpu is None or num_accepted_tokens is None:
        return _stands_aside("not a speculative-decode build", rows)
    if getattr(builder, "mamba_aligned_state_indices", None) is not None:
        return _stands_aside("the state indices come precomputed", rows)
    mode = builder.vllm_config.cache_config.mamba_cache_mode
    if mode != "align":
        return _stands_aside(f"the Mamba cache mode is {mode!r}, not 'align'", rows)
    spec_masks_cpu = num_decode_draft_tokens_cpu >= 0
    num_spec_decodes = int(spec_masks_cpu.sum())
    if num_spec_decodes == 0:
        return _stands_aside("no speculative decode in the batch", rows)
    batch_size = m.num_reqs
    if batch_size > builder.decode_cudagraph_max_bs:
        return _stands_aside("a batch larger than the graph's buffers", rows)
    query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
    if spec_masks_cpu.shape[0] != batch_size or query_lens_cpu.shape[0] != batch_size:
        return _stands_aside("draft counts or token offsets of another batch size", rows)
    # the speculative rows first, then rows without tokens only: vLLM's build then counts no prefill and no plain
    # decode, and slices the leading rows as they are staged here
    if not bool(spec_masks_cpu[:num_spec_decodes].all()):
        return _stands_aside("speculative decodes that are not the batch's leading rows", rows)
    if num_spec_decodes < batch_size and bool((query_lens_cpu[num_spec_decodes:] != 0).any()):
        return _stands_aside("a prefill or a plain decode among the rows", rows)
    num_spec_decode_tokens = int(query_lens_cpu.sum())
    if not stage_spec_decode(builder, num_spec_decodes, num_spec_decode_tokens):
        return _stands_aside("a batch vLLM does not stage for a full CUDA graph", rows)
    num_slots = builder.num_spec + 1
    block_table, seq_lens, query_start_loc = m.block_table_tensor, m.seq_lens, m.query_start_loc
    if 1 + builder.kv_cache_spec.num_speculative_blocks < num_slots or block_table.shape[-1] < num_slots:
        return _stands_aside("fewer state blocks a request than slots", rows)
    spec_token_size = min(num_spec_decodes * num_slots, rows)
    operands = (block_table, seq_lens, query_start_loc, num_accepted_tokens)
    if (
        spec_token_size < 1
        or not _int32_rows(block_table, num_spec_decodes, dims=2)
        or not _int32_rows(seq_lens, num_spec_decodes)
        or not _int32_rows(query_start_loc, num_spec_decodes + 1)
        or not _int32_rows(num_accepted_tokens, num_spec_decodes)
        or len({x.device for x in operands}) != 1
    ):
        return _stands_aside("operands the contract does not state", rows)
    if block_table.is_cuda and torch.cuda.is_current_stream_capturing():
        return _stands_aside("a build inside a graph capture's stream", rows)
    try:
        metadata_cls = importlib.import_module(_GDN).GDNAttentionMetadata
    except (ImportError, AttributeError):
        return _stands_aside("vLLM's GDNAttentionMetadata is not where the route reads it", rows)

    uniform_spec_sequence_length = None
    if not adaptive_verification(builder):
        first = int(query_lens_cpu[0])
        if first > 0 and bool(torch.all(query_lens_cpu[:num_spec_decodes] == first)):
            uniform_spec_sequence_length = first

    staged = (
        builder.spec_state_indices_tensor[:batch_size],
        builder.spec_sequence_masks[:batch_size],
        builder.spec_token_indx[:spec_token_size],
        builder.spec_query_start_loc[: batch_size + 1],
        builder.num_accepted_tokens[:batch_size],
    )
    result = kimi_k3_kda_spec_meta(
        block_table[:num_spec_decodes],
        seq_lens[:num_spec_decodes],
        query_start_loc[: num_spec_decodes + 1],
        num_accepted_tokens[:num_spec_decodes],
        *staged,
        block_size=builder.kv_cache_spec.block_size,
    )
    if isinstance(result, FallbackReason):
        return _stands_aside(f"the op declines ({result.value})", rows, result)
    _said(f"serves: first at {rows} rows")
    state_indices, sequence_masks, token_indx, spec_query_start_loc, accepted = staged
    return metadata_cls(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=num_spec_decodes,
        num_spec_decode_tokens=num_spec_decode_tokens,
        num_actual_tokens=m.num_actual_tokens,
        spec_query_start_loc=spec_query_start_loc,
        spec_state_indices_tensor=state_indices,
        spec_sequence_masks=sequence_masks,
        spec_sequence_masks_cpu=spec_masks_cpu,
        spec_token_indx=token_indx,
        non_spec_token_indx=builder.non_spec_token_indx[:0],
        num_accepted_tokens=accepted,
        uniform_spec_sequence_length=uniform_spec_sequence_length,
    )


@vllm_route(
    "vllm.models.kimi_k3.amd.kda_metadata.KimiK3ROCmKDAMetadataBuilder.build",
    f"{_GDN}.GDNAttentionMetadataBuilder.build",
    versions=_VERSIONS,
)
def _build(
    self,
    common_prefix_len,
    common_attn_metadata,
    num_accepted_tokens=None,
    num_decode_draft_tokens_cpu=None,
    fast_build=False,
):
    """The GDN build Kimi-K3.1's KDA builder calls for each of its groups (``super().build``): a staged
    speculative-decode batch through ``staged_build``, any other back to vLLM. What the KDA builder does with the
    metadata afterwards (its prefill schedules, its checkpoint rows, the chunk counts) is vLLM's, as before."""
    return staged_build(self, common_attn_metadata, num_accepted_tokens, num_decode_draft_tokens_cpu)
