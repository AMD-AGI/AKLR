# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.attn_res.contract import KIMI_K3_ATTN_RES, KIMI_K3_ATTN_RES_FP8

__all__ = ["kimi_k3_attn_res", "kimi_k3_attn_res_fp8"]

# the rows a call goes in where its own count has no kernel, largest first: counts the kernels' files hold (the
# kernel is the same at every count); what is left under the smallest is one more chunk
_CHUNKS = (4096, 2048, 1024, 512, 256)
# the dispatcher's answers that depend on the rows alone, not on the operands' addresses: a chunk of rows it gave
# one of is not asked again
_FOR_THE_ROWS = frozenset(
    (FallbackReason.NO_WORKLOAD, FallbackReason.NOT_MEASURED, FallbackReason.NOT_QUALIFIED)
)
# (the call's attrs and shapes, rows) the dispatcher declined for the rows
_DECLINED: set[tuple] = set()


@api(KIMI_K3_ATTN_RES)
def kimi_k3_attn_res(
    prefix,
    bank,
    score_norm_weight,
    score_proj_weight,
    n_valid_rows=8,
    write_bank=False,
    addend=None,
    norm_weight=None,
    score_eps=1e-5,
    norm_eps=1e-5,
    out_dtype=None,
    out=None,
): ...


@api(KIMI_K3_ATTN_RES_FP8)
def kimi_k3_attn_res_fp8(
    prefix,
    bank,
    score_norm_weight,
    score_proj_weight,
    n_valid_rows=8,
    write_bank=False,
    addend=None,
    norm_weight=None,
    score_eps=1e-5,
    norm_eps=1e-5,
    quantized=None,
    scale=None,
): ...


@vllm_route(
    "vllm.models.kimi_k3.amd.linear._apply_attn_res",
    "vllm.models.kimi_k3.amd.linear.attn_res",
    versions=("0.32.1rc1.dev276", "0.33.0rc1.dev910", "0.33.0", "0.34.0"),
)
def _attn_res(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    *,
    quant_dtype=None,
):
    """Every attention residual of Kimi-K3's decoder layers and the one before its final norm, and with quant_dtype
    the per-token fp8 out for the linear after it (as (out, scale)). vLLM writes the bank only at row num_blocks.

    The op is row by row, and the dispatcher holds a kernel at the row counts its files measured: a call of more
    than ``_CHUNKS[-1]`` rows whose own count it declines goes in chunks (``_chunks``), each into its rows of one
    output; vLLM's kernel runs the chunks it declines, copied in. A call a CUDA graph captures (a decode step's
    rows, not a prefill's) does not go in chunks: the graph would only hold the copies."""
    # fnuz fp8 (vLLM's 224 for its largest value) no contract states
    if block_write_idx not in (-1, num_blocks) or quant_dtype not in (None, torch.float8_e4m3fn):
        return FallbackReason.OUT_OF_CONTRACT
    op = kimi_k3_attn_res if quant_dtype is None else kimi_k3_attn_res_fp8
    attrs = dict(
        n_valid_rows=num_blocks,
        write_bank=block_write_idx >= 0,
        norm_weight=output_norm_weight,
        score_eps=eps,
        norm_eps=output_norm_eps,
    )
    served = op(prefix, blocks, norm_weight, qk_weight, addend=delta, **attrs)
    if (
        not isinstance(served, FallbackReason)
        or served not in _FOR_THE_ROWS
        or len(prefix) <= _CHUNKS[-1]
        or torch.cuda.is_current_stream_capturing()
    ):
        return served

    def vllm(rows: slice):
        """vLLM's kernel on ``rows``: its outputs, newly allocated."""
        return original(_attn_res)(
            prefix[rows], None if delta is None else delta[rows], blocks[rows], norm_weight, qk_weight,
            output_norm_weight, num_blocks, block_write_idx, eps, output_norm_eps, quant_dtype=quant_dtype,
        )  # fmt: skip

    key = (
        op.__name__,
        num_blocks,
        block_write_idx >= 0,
        delta is None,
        output_norm_weight is None,
        blocks.shape[1:],
    )
    if quant_dtype is None:
        outs = {"out": torch.empty_like(prefix)}
    else:
        outs = {
            "quantized": torch.empty(prefix.shape, dtype=quant_dtype, device=prefix.device),
            "scale": torch.empty((len(prefix), 1), dtype=torch.float32, device=prefix.device),
        }
    start = vllms = 0  # vllms: the first row neither a served chunk nor vLLM has run yet
    for size in _chunks(len(prefix)):
        rows = slice(start, start + size)
        start += size
        if (key, size) in _DECLINED:
            continue
        addend = None if delta is None else delta[rows]
        chunk = {name: out[rows] for name, out in outs.items()}
        reason = op(prefix[rows], blocks[rows], norm_weight, qk_weight, addend=addend, **attrs, **chunk)
        if isinstance(reason, FallbackReason):
            if reason in _FOR_THE_ROWS:
                _DECLINED.add((key, size))
            continue
        if vllms < rows.start:
            _copy_into(outs, vllm(slice(vllms, rows.start)), slice(vllms, rows.start))
        vllms = rows.stop
    if vllms == 0:  # no chunk served: nothing ran, the whole call is vLLM's
        return served
    if vllms < len(prefix):
        _copy_into(outs, vllm(slice(vllms, len(prefix))), slice(vllms, len(prefix)))
    return outs["out"] if quant_dtype is None else (outs["quantized"], outs["scale"])


def _chunks(rows: int) -> list[int]:
    """``rows`` as ``_CHUNKS`` counts, largest first, then what is left under the smallest."""
    sizes = []
    for size in _CHUNKS:
        while rows >= size:
            sizes.append(size)
            rows -= size
    return sizes + [rows] if rows else sizes


def _copy_into(outs: dict, result, rows: slice) -> None:
    """vLLM's ``result`` on ``rows`` (its out, or its (out, scale)) into those rows of ``outs``."""
    for out, part in zip(outs.values(), result if isinstance(result, tuple) else (result,), strict=True):
        out[rows].copy_(part.view(out[rows].shape))
