# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer metadata of a decode step, staged by one launch.

vLLM builds the indexer's metadata in ``KimiK3IndexerMetadataBuilder.build`` (``models/kimi_k3/common/dsa_cache.py``),
which maps the step's slots and then calls ``DeepseekV32IndexerMetadataBuilder.build``
(``v1/attention/backends/mla/indexer.py``), once a step. On a decode step that build fills five buffers the full
CUDA graph reads, with a Triton kernel and some twenty torch launches on a handful of elements (23 launches for a
step without padding, three of them device copies). This module's one route takes that call: where the step is
live requests of one window each and padding (``staged_build``'s conditions), ``kimi_k3_indexer_decode_meta``
writes the five buffers in one launch and the route returns the metadata vLLM's build returns for the step, its
tensors the same views of the builder's buffers. Any other step (a prefill, rows of mixed lengths, a builder on
another path, operands the contract does not state) is vLLM's own build, untouched, and so is a step the op
declines. A build for a graph capture is the same call on the capture's dummy batch: it fills the same buffers and
returns the same views, which is all a capture records of it.

vLLM zeroes the local lengths from the step's tokens to the buffer's end at every build. The op zeroes them as far
as an earlier build may have left any: the route keeps, per builder, how far the last served build wrote, and
takes the whole buffer after any build it did not serve (every build of the builder passes through the route, and
nothing else writes the buffer under decode context parallelism).

Each worker's log says what the route does, at warning level, each line once: ``aklr indexer metadata route
serves: first at <rows> rows`` at the first step of that many decode rows; ``... stands aside: <why>, first at
<rows> rows`` for each distinct reason a call went back to vLLM."""

from __future__ import annotations

import functools
import importlib
import logging
import weakref

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.indexer_decode_meta.contract import KIMI_K3_INDEXER_DECODE_META

__all__ = ["kimi_k3_indexer_decode_meta", "staged_build"]

_LOGGER = logging.getLogger(__name__)
# what the route has said in this process: each line once
_SEEN: set[str] = set()
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
_INDEXER = "vllm.v1.attention.backends.mla.indexer"
# per builder, the entries of its local lengths that may be nonzero: those of the last build, where the route
# served it; no entry after any other build (the whole buffer)
_WRITTEN: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@api(KIMI_K3_INDEXER_DECODE_META)
def kimi_k3_indexer_decode_meta(
    block_table,
    seq_lens,
    expanded_block_table,
    staged_seq_lens,
    staged_per_req_decode_lens,
    window=5,
    dcp_size=8,
    dcp_rank=0,
    cp_interleave=1,
    staged_global_seq_lens=None,
    staged_decode_lens=None,
): ...


def _said(line: str, key: str | None = None) -> None:
    """One line of the route's in this worker's log, at warning level (it shows at any vLLM log level), once."""
    if (key or line) not in _SEEN:
        _SEEN.add(key or line)
        _LOGGER.warning("aklr indexer metadata route %s", line)


def _stands_aside(
    why: str, rows: int, reason: FallbackReason = FallbackReason.OUT_OF_CONTRACT
) -> FallbackReason:
    _said(f"stands aside: {why}, first at {rows} rows", key=why)
    return reason


def _dense_int32(tensor, rows: int, dims: int = 1) -> bool:
    """Whether ``tensor`` holds ``rows`` dense int32 rows of ``dims`` dimensions."""
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.int32
        and tensor.dim() == dims
        and tensor.shape[0] >= rows
        and tensor.stride(-1) == 1
    )


def _rows(tensor, rows: int):
    """The first ``rows`` rows of ``tensor``: itself where they are all it holds (no view made)."""
    return tensor if tensor.shape[0] == rows else tensor[:rows]


@functools.lru_cache(maxsize=1024)
def _window_offsets(n_live: int, n_rows: int, window: int) -> list[int]:
    """The token offsets of ``n_rows`` rows, the first ``n_live`` a window each and the others empty."""
    return [min(row, n_live) * window for row in range(n_rows + 1)]


def staged_build(builder, common_attn_metadata):
    """vLLM's ``DeepseekV32IndexerMetadataBuilder.build`` of a decode step of live requests of one window each and
    padding: ``builder``'s five buffers written by ``kimi_k3_indexer_decode_meta`` and the
    ``DeepseekV32IndexerMetadata`` vLLM returns for the step; a ``FallbackReason`` for any other step, with nothing
    written.

    The conditions are host-side, from what vLLM's build decides with (no device read): the builder on the path
    the Kimi-K3.1 image takes on ROCm (tokens flattened: no varlen kernel and no native one; no compression, no
    prefill context parallelism, no adaptive verification, no DeepGEMM schedule; decode context parallelism on);
    every row of the step at most the decode threshold, so that vLLM's split counts no prefill; the leading rows
    all of one length of at least two tokens, a window, and every later row empty; the step's tokens within the
    builder's buffers; and the operands as the op's contract states them (dense int32 rows on one device, the two
    block tables of one width, outside a graph capture's stream)."""
    m = common_attn_metadata
    # after any build but one served below, the local lengths may be nonzero anywhere
    written = _WRITTEN.pop(builder, None)
    num_decodes, num_decode_tokens = m.num_reqs, m.num_actual_tokens
    rows = num_decode_tokens
    if (
        builder.supports_varlen
        or not builder.use_flattening
        or builder.compress_ratio != 1
        or builder.use_pcp
        or builder.use_adaptive_verification
    ):
        return _stands_aside("a builder off the flattened decode path", rows)
    if builder.dcp_world_size <= 1 or m.dcp_local_seq_lens is None:
        return _stands_aside("no decode context parallelism", rows)
    if num_decode_tokens == 0 or m.max_query_len > builder.decode_threshold:
        return _stands_aside("a prefill among the rows, or no token", rows)
    # the rows' token offsets as vLLM reads them, on the host (one read, then plain integers)
    offsets = _rows(m.query_start_loc_cpu, num_decodes + 1).tolist()
    window = offsets[1] - offsets[0] if len(offsets) > 1 else 0
    n_live = offsets[-1] // window if window >= 2 else 0
    if not n_live or offsets != _window_offsets(n_live, num_decodes, window):
        return _stands_aside("rows that are not one window each, then empty", rows)
    live_tokens = n_live * window
    seq_lens_buffer, expanded = builder.decode_seq_lens_buffer, builder.expanded_block_table_buffer
    block_table, seq_lens = m.block_table_tensor, m.seq_lens
    if (
        not live_tokens <= num_decode_tokens <= min(expanded.shape[0], seq_lens_buffer.shape[0])
        or num_decodes > num_decode_tokens
    ):
        return _stands_aside("a step past the builder's buffers", rows)
    if (
        not _dense_int32(block_table, n_live, dims=2)
        or not _dense_int32(seq_lens, n_live)
        or not _dense_int32(expanded, num_decode_tokens, dims=2)
        or block_table.shape[1] != expanded.shape[1]
        or block_table.device != seq_lens.device
    ):
        return _stands_aside("operands the contract does not state", rows)
    if block_table.is_cuda and torch.cuda.is_current_stream_capturing():
        return _stands_aside("a build inside a graph capture's stream", rows)
    try:
        indexer = importlib.import_module(_INDEXER)
        metadata_cls, decode_cls = (
            indexer.DeepseekV32IndexerMetadata,
            indexer.DeepSeekV32IndexerDecodeMetadata,
        )
        has_schedule = indexer.current_platform.is_cuda() and indexer.has_deep_gemm()
    except (ImportError, AttributeError):
        return _stands_aside("vLLM's indexer module is not as the route reads it", rows)
    if has_schedule:
        return _stands_aside("a DeepGEMM schedule to build", rows)

    # the local lengths are zeroed as far as an earlier build may have left any
    n_staged = seq_lens_buffer.shape[0] if written is None else max(num_decode_tokens, written)
    token_tables = _rows(expanded, num_decode_tokens)
    staged = dict(
        staged_seq_lens=_rows(seq_lens_buffer, n_staged),
        staged_per_req_decode_lens=_rows(builder.per_req_decode_lens_buffer, num_decodes),
        staged_global_seq_lens=_rows(builder.global_decode_seq_lens_buffer, num_decode_tokens),
        staged_decode_lens=_rows(builder.decode_lens_buffer, num_decode_tokens),
    )
    result = kimi_k3_indexer_decode_meta(
        _rows(block_table, n_live),
        _rows(seq_lens, n_live),
        token_tables,
        window=window,
        dcp_size=builder.dcp_world_size,
        dcp_rank=builder.dcp_rank,
        cp_interleave=builder.cp_kv_cache_interleave_size,
        **staged,
    )
    if isinstance(result, FallbackReason):
        return _stands_aside(f"the op declines ({result.value})", rows, result)
    _WRITTEN[builder] = live_tokens
    _said(f"serves: first at {rows} rows")
    decode = decode_cls(
        block_table=token_tables,
        seq_lens=_rows(staged["staged_seq_lens"], num_decode_tokens).unsqueeze(-1),
        decode_lens=staged["staged_decode_lens"],
        requires_padding=False,
        schedule_metadata=builder.scheduler_metadata_buffer,
        indices=None,
        global_seq_lens=staged["staged_global_seq_lens"],
        per_req_decode_lens=staged["staged_per_req_decode_lens"],
        decode_is_uniform=n_live == num_decodes,
        write_max_decode_len=window,
        query_start_loc=_rows(m.query_start_loc, num_decodes + 1),
    )
    return metadata_cls(
        seq_lens=m.seq_lens,
        max_seq_len=m.max_seq_len,
        slot_mapping=m.slot_mapping,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=decode,
        block_table=m.block_table_tensor,
    )


@vllm_route(
    "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerMetadataBuilder.build",
    f"{_INDEXER}.DeepseekV32IndexerMetadataBuilder.build",
    versions=_VERSIONS,
)
def _build(self, common_prefix_len, common_attn_metadata, fast_build=False):
    """The indexer build Kimi-K3.1's builder calls after it has mapped the step's slots (``super().build``): a
    decode step of whole windows through ``staged_build``, any other back to vLLM. What Kimi's builder does around
    it (the slot mapping before, the prefill plan after) is vLLM's, as before.

    The build runs in the step's head: before the model's forward, and for a graph capture before the capture is
    entered (once for its eager pass, once for the capture). It calls nothing another route hooks and the op is
    never asked inside a capture, so every other route sees the calls it saw, on metadata of the same values and
    views."""
    return staged_build(self, common_attn_metadata)
