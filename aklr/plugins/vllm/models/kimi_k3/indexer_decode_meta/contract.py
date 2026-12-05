# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer metadata of a decode step, as vLLM stages it for a full CUDA graph
(``DeepseekV32IndexerMetadataBuilder.build`` in ``v1/attention/backends/mla/indexer.py``, which Kimi's builder in
``models/kimi_k3/common/dsa_cache.py`` calls once a step).

The indexer scores every token of the step on its own (vLLM flattens a request's window of tokens: no kernel on
ROCm takes five rows a request), so the builder gives each token the request's block-table row and the length of
context it may see, in the whole sequence and in this rank's share of it under decode context parallelism. vLLM
writes these with a Triton kernel and some twenty torch launches on five to a few hundred elements (a
``torch.diff``, two ``repeat_interleave``s, the arithmetic of the DCP share, three device copies): this op states
what the builder's five buffers hold afterwards, every value an int32."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, IntRangeDistribution, ToleranceBound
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
from aklr.plugins.vllm.models.kimi_k3.indexer_decode_meta.baseline import KimiK3IndexerDecodeMetaBaseline
from aklr.plugins.vllm.models.kimi_k3.indexer_decode_meta.reference import KimiK3IndexerDecodeMetaReference

__all__ = ["CONTRACTS", "KIMI_K3_INDEXER_DECODE_META"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_MAX_REQS = 4096
_MAX_TOKENS = 1 << 20
# physical KV pages drawn this far
_MAX_PAGE = (1 << 24) - 1

KIMI_K3_INDEXER_DECODE_META = OpContract(
    contract_id="kimi_k3_indexer_decode_meta@1.0",
    description=(
        "A decode step of n_reqs rows and n_tokens tokens whose first n_live rows are live requests of window "
        "tokens each, token t of the step the token t % window of request t // window; the rest are padding. For a "
        "live token, g = seq_lens[t // window] - window + t % window + 1, the tokens of its sequence it may see: "
        "staged_global_seq_lens[t] = g and staged_seq_lens[t] is this rank's share of them under decode context "
        "parallelism, floor(g / (cp_interleave * dcp_size)) * cp_interleave + clamp(g mod (cp_interleave * "
        "dcp_size) - dcp_rank * cp_interleave, 0, cp_interleave) (vLLM's get_dcp_local_seq_lens), and row t of "
        "expanded_block_table is row t // window of block_table. For every later token both lengths are 0 (the "
        "share as far as staged_seq_lens reaches, past the step's tokens too) and expanded_block_table[t, 0] = 0, "
        "the row's other columns left as they were. staged_decode_lens[t] = 1 for every token. "
        "staged_per_req_decode_lens[r] is window for a live request, 0 for a padding row. Nothing else is written."
    ),
    op_type="indexer_decode_meta",
    axes={
        "n_live": axis("Live requests: the step's leading rows.", 1, _MAX_REQS, is_var=True, any_size=True),
        "table_width": axis("Columns of the block table.", 1, 1 << 20, is_var=True, any_size=True),
        "n_reqs": axis(
            "Rows of the step: the live requests, then the padding rows.",
            1,
            _MAX_REQS,
            is_var=True,
            any_size=True,
        ),
        "n_tokens": axis(
            "Tokens of the step, the graph's padding tokens after the live requests' included.",
            1,
            _MAX_TOKENS,
            is_var=True,
            any_size=True,
        ),
        "n_staged": axis(
            "Entries of the local lengths staged: the step's tokens, then those an earlier step left that are "
            "zeroed.",
            1,
            _MAX_TOKENS,
            is_var=True,
            any_size=True,
        ),
    },
    attrs={
        "window": attr(
            "Tokens of a live request: its draft tokens and one.",
            5,
            2,
            3,
            4,
            6,
            7,
            8,
            default=5,
            param_name="window",
            abbrev="window",
        ),
    },
    constraints=(
        "n_live <= n_reqs",
        "n_live * window <= n_tokens",
        "n_reqs <= n_tokens",
        "n_tokens <= n_staged",
    ),
    inputs={
        "block_table": TensorSpec(
            description="The live requests' rows of the indexer's block table: each request's KV pages.",
            shape=("n_live", "table_width"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=_MAX_PAGE),
        ),
        "seq_lens": TensorSpec(
            description="Each live request's sequence length, this step's tokens included.",
            shape=("n_live",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="window", hi=_MAX_TOKENS),
        ),
        "expanded_block_table": TensorSpec(
            description=(
                "The block-table row of each of the step's tokens (the builder's expanded_block_table_buffer), "
                "holding what earlier steps left: a live token's row is written, a later token's first column."
            ),
            shape=("n_tokens", "table_width"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=_MAX_PAGE),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "dcp_size": ScalarSpec(
            description="Ranks of the decode context parallel group.",
            dtype=DType.INT32,
            interval=(1, 1024),
            default=8,
        ),
        "dcp_rank": ScalarSpec(
            description="This rank in the group, below dcp_size.",
            dtype=DType.INT32,
            interval=(0, 1023),
            default=0,
        ),
        "cp_interleave": ScalarSpec(
            description="Tokens a rank takes in its turn (vLLM's cp_kv_cache_interleave_size).",
            dtype=DType.INT32,
            interval=(1, 1 << 20),
            default=1,
        ),
    },
    outputs={
        "staged_seq_lens": TensorSpec(
            description="Each token's context length in this rank's share (the builder's decode_seq_lens_buffer).",
            shape=("n_staged",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "staged_global_seq_lens": TensorSpec(
            description="Each token's context length in the whole sequence (the builder's "
            "global_decode_seq_lens_buffer).",
            shape=("n_tokens",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "staged_decode_lens": TensorSpec(
            description="1 a token: each is scored as a row of its own (the builder's decode_lens_buffer).",
            shape=("n_tokens",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "staged_per_req_decode_lens": TensorSpec(
            description="Each row's tokens of the step (the builder's per_req_decode_lens_buffer).",
            shape=("n_reqs",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3IndexerDecodeMetaReference(),
    baseline=KimiK3IndexerDecodeMetaBaseline(),
)

CONTRACTS = (KIMI_K3_INDEXER_DECODE_META,)
