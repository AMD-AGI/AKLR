# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.contract.fastkey import FastKeyCodec
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3 import row_shard
from aklr.plugins.vllm.models.kimi_k3.attn_res.contract import KIMI_K3_ATTN_RES, KIMI_K3_ATTN_RES_FP8

__all__ = ["kimi_k3_attn_res", "kimi_k3_attn_res_fp8"]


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
): ...


@vllm_route(
    "vllm.models.kimi_k3.amd.linear._apply_attn_res",
    "vllm.models.kimi_k3.amd.linear.attn_res",
    versions=("0.32.1rc1.dev276", "0.33.0rc1.dev910", "0.33.0", "0.34.0", "0.35.0", "0.36.0"),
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
    the per-token fp8 out for the linear after it (as (out, scale)). vLLM writes the bank only at row num_blocks. In a
    row-sharded prefill step (``row_shard``) it runs on this rank's rows, as the implementation the whole step's would
    run: AKLR's where its kernels serve the step's rows, else vLLM's, whatever serves a rank's."""
    if row_shard.sharding(prefix.shape[0]):
        whole = _op_call(
            prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
            output_norm_eps, quant_dtype,
        )  # fmt: skip
        ours = not isinstance(whole, FallbackReason) and _serves(*whole[1:])
        return row_shard.attn_res(
            _own_rows_read if ours else _vllm_read, prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight,
            num_blocks, block_write_idx, eps, output_norm_eps, quant_dtype,
        )  # fmt: skip
    return _read(
        prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
        output_norm_eps, quant_dtype,
    )  # fmt: skip


def _own_rows_read(*args, quant_dtype=None):
    """The residual read of a rank's rows where AKLR serves the whole step's: AKLR's op, vLLM's own where it declines."""
    out = _read(*args, quant_dtype)
    if isinstance(out, FallbackReason):
        return _vllm_read(*args, quant_dtype=quant_dtype)
    return out


def _vllm_read(*args, quant_dtype=None):
    return original(_attn_res)(*args, quant_dtype=quant_dtype)


def _serves(contract, operands: tuple, options: dict) -> bool:
    """Whether ``contract``'s committed kernels serve the call's Point, asked of the dispatcher's table: no call, and no
    graph capture's warm state."""
    table = DispatcherRegistry.default().dispatcher(contract).table
    if table is None:
        return False
    named = dict(zip((p.name for p in contract.api_params), operands, strict=False)) | options
    key = table.fast_key({p.name: named.get(p.name, p.default) for p in contract.api_params})
    return key is not None and table.match_key(key) in table.runnables


def _served_reads(rows: int, hidden: int, blocks: int) -> set:
    """The residual reads of ``hidden``-wide streams over ``blocks`` bank rows that AKLR's kernels serve at ``rows``
    rows, each as its contract and Point without the rows."""
    found = set()
    for contract in (KIMI_K3_ATTN_RES, KIMI_K3_ATTN_RES_FP8):
        table = DispatcherRegistry.default().dispatcher(contract).table
        if table is None:
            continue
        codec = FastKeyCodec.from_contract(contract)
        for key in table.runnables:
            point = codec.to_point(key)
            axes = dict(point.axes)
            if axes.pop("n_tokens") == rows and axes == {"hidden_size": hidden, "n_bank_rows": blocks}:
                found.add(
                    (
                        contract.contract_id,
                        tuple(sorted(point.attrs.items())),
                        tuple(sorted(point.dtypes.items())),
                        point.layout_variant_name,
                    )
                )
    return found


def own_rows_serve_the_same_reads(rows: int, own: int, hidden: int, blocks: int) -> bool:
    """Whether every residual read AKLR serves at a step's ``rows`` rows it serves at a rank's ``own`` rows too: then each
    read of a row-sharded step runs the implementation the whole step's would."""
    return _served_reads(rows, hidden, blocks) <= _served_reads(own, hidden, blocks)


def _read(
    prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
    output_norm_eps, quant_dtype,
):  # fmt: skip
    call = _op_call(
        prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
        output_norm_eps, quant_dtype,
    )  # fmt: skip
    if isinstance(call, FallbackReason):
        return call
    op, _, operands, options = call
    return op(*operands, **options)


def _op_call(
    prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
    output_norm_eps, quant_dtype,
):  # fmt: skip
    """The residual read as AKLR's op, its contract, its four operands and its options, else why no op states it."""
    # fnuz fp8 (vLLM's 224 for its largest value) no contract states
    if block_write_idx not in (-1, num_blocks) or quant_dtype not in (None, torch.float8_e4m3fn):
        return FallbackReason.OUT_OF_CONTRACT
    if quant_dtype is None:
        op, contract = kimi_k3_attn_res, KIMI_K3_ATTN_RES
    else:
        op, contract = kimi_k3_attn_res_fp8, KIMI_K3_ATTN_RES_FP8
    options = {
        "n_valid_rows": num_blocks,
        "write_bank": block_write_idx >= 0,
        "addend": delta,
        "norm_weight": output_norm_weight,
        "score_eps": eps,
        "norm_eps": output_norm_eps,
    }
    return op, contract, (prefix, blocks, norm_weight, qk_weight), options
