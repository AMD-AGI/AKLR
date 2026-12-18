# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode step under decode context parallelism on vLLM 0.35 (``rocm_aiter_mla_sparse``'s
``merge_dcp_scores``): each rank has every rank's local top-k candidates' scores of a row, rank-major, and keeps the
ones of its own in the row's global top-k, as physical KV slots of its page table. vLLM runs aiter's decode top-k of
each row (only its topk-th value is read), then a Triton selection; the op is the selection in one launch. vLLM's
CSR packing of the kept slots stays its own."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, IntRangeDistribution, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_dcp_select.baseline import KimiK3DsaDcpSelectBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_dcp_select.reference import KimiK3DsaDcpSelectReference

__all__ = ["CONTRACTS", "KIMI_K3_DSA_DCP_SELECT"]

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
# slots and counts are integers: every one exact
_EXACT = ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0)

KIMI_K3_DSA_DCP_SELECT = OpContract(
    contract_id="kimi_k3_dsa_dcp_select@1.0",
    description=(
        "key(s): a float32 score's order-preserving int32 (NaN below -inf). Per row: t = the topk-th largest key of the "
        "row's world * topk scores (rank-major); room = topk - (keys of the row's topk largest above t), less, where this rank has "
        "a live candidate tied at t, the keys equal to t of the ranks before it. This rank's candidate c (key of "
        "scores[row, rank, c], local = local_indices[row, c]) is kept where local >= 0 and its key is above "
        "t, or its key is t and fewer than room of this rank's live candidates tied at t come before it. The kept "
        "ones in candidate order, as page_table[row, local // page_size] * block_stride_rows + local % page_size, "
        "fill staging[row] from its start, -1 after; counts[row] is how many (vLLM's _select_owned_slots on aiter's "
        "decode top-k). Every page_table[row, p] * block_stride_rows + page_size - 1 is below 2**31 (int32 slots, as "
        "vLLM's)."
    ),
    op_type="dsa_dcp_select",
    axes={
        "n_rows": axis("Rows of the decode step.", 1, 65536, is_var=True),
        "topk": axis("Candidates of a row each rank brings (the indexer's top-k).", 1, 4096),
        "world": axis("Ranks of the DCP group.", 2, 8),
        "n_pages": axis("Pages of a row's table.", 1, 65536, is_var=True, any_size=True),
    },
    attrs={
        # 1024: Kimi-K3.1's DSA KV cache blocks on vLLM 0.35 (attn_metadata.block_size)
        "page_size": attr(
            "KV rows a page holds.", 64, 16, 32, 128, 256, 1024, default=64, param_name="page_size"
        ),
    },
    inputs={
        "scores": TensorSpec(
            description="Every rank's candidates' scores of each row, rank by rank (the gathered DCP scores).",
            shape=("n_rows", "world", "topk"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "local_indices": TensorSpec(
            description="This rank's candidates of each row: KV rows of its shard, -1 for none.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=-1, hi="n_pages * page_size - 1"),
        ),
        "page_table": TensorSpec(
            description="Each row's pages of this rank's KV cache (vLLM's block table rows of the row's request).",
            shape=("n_rows", "n_pages"),
            dtype=_INT32,
            # below 2**31 // 34320: a page's slots stay int32 at the largest block stride
            distribution=IntRangeDistribution(lo=0, hi=62000),
        ),
        "rank": ScalarSpec(
            description="This rank in the DCP group.", dtype=DType.INT32, interval=(0, 7), default=0
        ),
        # vLLM 0.35's flat_kv_row_view of Kimi-K3.1's DSA cache: 34320. A slot, page * block_stride_rows + its row,
        # is int32 as vLLM's (_compact_dcp_indices): the caller's pages keep it below 2**31
        "block_stride_rows": ScalarSpec(
            description="KV rows from one page's start to the next's in the flat cache view.",
            dtype=DType.INT32,
            interval=(1, 34320),
            default=64,
        ),
    },
    outputs={
        "staging": TensorSpec(
            description="Each row's kept candidates as physical KV slots, from its start; -1 after.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "counts": TensorSpec(
            description="Each row's kept candidates.", shape=("n_rows",), dtype=_INT32, error_bounds=_EXACT
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3DsaDcpSelectReference(),
    baseline=KimiK3DsaDcpSelectBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_DCP_SELECT,)
