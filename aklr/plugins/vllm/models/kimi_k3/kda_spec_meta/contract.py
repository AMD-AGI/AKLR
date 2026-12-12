# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA attention metadata of a speculative-decode step, as vLLM stages it for a full CUDA graph
(``GDNAttentionMetadataBuilder.build`` in ``v1/attention/backends/gdn_attn.py``, which
``models/kimi_k3/amd/kda_metadata.py`` calls once per KDA group, three a step on Kimi-K3.1).

A decode step under DSPARK is a batch of speculative decodes alone: each request's window of tokens (the last
sampled one and its drafts), then the graph's padding rows. The graph reads five buffers the builder keeps: each
row's state slots, which rows are speculative, the tokens' index, the rows' token offsets and the tokens each
request accepted at its last step. vLLM fills them with a Triton gather, a host-to-device copy, two torch ops and
five device copies (nine launches a group, and a fill more per buffer with padding rows): this op states what they
hold afterwards, every value an integer or a bool."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import CuSeqlensDistribution, DType, IntRangeDistribution, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta.baseline import KimiK3KdaSpecMetaBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta.reference import KimiK3KdaSpecMetaReference

__all__ = ["CONTRACTS", "KIMI_K3_KDA_SPEC_META"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_MAX_REQS = 4096
# physical state blocks drawn this far
_MAX_BLOCK = (1 << 24) - 1

KIMI_K3_KDA_SPEC_META = OpContract(
    contract_id="kimi_k3_kda_spec_meta@1.0",
    description=(
        "A batch of n_reqs rows whose first n_spec are speculative decodes, the rest padding. For a speculative row "
        'r, first = max(floor((seq_lens[r] - 1) / block_size), 0), the block of its last token (vLLM\'s "align" '
        "Mamba cache mode), and staged_state_indices[r, s] = block_table[r, first + s] for each of its n_slots "
        "slots; a padding row's slots are 0 (vLLM's null block). staged_sequence_masks[r] = r < n_spec. "
        "staged_token_indx[t] = t. staged_query_start_loc[r] = query_start_loc[min(r, n_spec)] for r of 0 to "
        "n_reqs. staged_num_accepted_tokens[r] = num_accepted_tokens[r] for a speculative row, 1 for a padding "
        "row. Nothing else is written."
    ),
    op_type="kda_spec_meta",
    axes={
        "n_spec": axis(
            "Speculative decodes: the batch's leading rows.", 1, _MAX_REQS, is_var=True, any_size=True
        ),
        "n_reqs": axis(
            "Rows of the batch: the speculative decodes, then the padding rows.",
            1,
            _MAX_REQS,
            is_var=True,
            any_size=True,
        ),
        "n_slots": axis("State slots of a request's window: its draft tokens and one.", 1, 16),
        "table_width": axis("Columns of the block table.", 1, 1 << 20, is_var=True, any_size=True),
        "n_spec_offsets": axis(
            "Token offsets of the speculative decodes: one more than them.",
            2,
            _MAX_REQS + 1,
            is_var=True,
            any_size=True,
        ),
        "n_offsets": axis(
            "Token offsets staged: one more than the batch's rows.",
            2,
            _MAX_REQS + 1,
            is_var=True,
            any_size=True,
        ),
        "n_tokens": axis(
            "Tokens of the speculative decodes (vLLM stages min(n_spec * n_slots, the batch's tokens)).",
            1,
            _MAX_REQS * 16,
            is_var=True,
            any_size=True,
        ),
    },
    attrs={
        # the window starts at the block of a row's last token: the size bounds the sequence lengths drawn
        "block_size": attr(
            "Tokens of a state block (the KDA group's KV cache spec's block_size).",
            16,
            1152,
            param_name="block_size",
        ),
    },
    constraints=(
        "n_spec <= n_reqs",
        "n_spec_offsets == n_spec + 1",
        "n_offsets == n_reqs + 1",
        "table_width >= n_slots",
    ),
    inputs={
        "block_table": TensorSpec(
            description="The speculative decodes' rows of the KDA group's block table: each request's state blocks.",
            shape=("n_spec", "table_width"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=_MAX_BLOCK),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each speculative decode's sequence length with this step's tokens; its window of n_slots blocks "
                "lies within its block-table row."
            ),
            shape=("n_spec",),
            dtype=_INT32,
            # the window's first column, floor((seq_len - 1) / block_size), at most table_width - n_slots
            distribution=IntRangeDistribution(lo=0, hi="(table_width - n_slots + 1) * block_size"),
        ),
        "query_start_loc": TensorSpec(
            description="The speculative decodes' token offsets in the batch: where each row's tokens start, and the end.",
            shape=("n_spec_offsets",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=0, total="n_tokens"),
        ),
        "num_accepted_tokens": TensorSpec(
            description="The tokens each speculative decode accepted at its last step.",
            shape=("n_spec",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=1, hi="n_slots"),
        ),
    },
    outputs={
        "staged_state_indices": TensorSpec(
            description="Each row's state slots (the builder's spec_state_indices_tensor).",
            shape=("n_reqs", "n_slots"),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "staged_sequence_masks": TensorSpec(
            description="Whether each row is a speculative decode (the builder's spec_sequence_masks).",
            shape=("n_reqs",),
            dtype=DTypeSpec(any_of=(DType.BOOL,)),
            error_bounds=_EXACT,
        ),
        "staged_token_indx": TensorSpec(
            description="The speculative tokens' index in the batch (the builder's spec_token_indx).",
            shape=("n_tokens",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "staged_query_start_loc": TensorSpec(
            description="The rows' token offsets, a padding row's the batch's end (the builder's spec_query_start_loc).",
            shape=("n_offsets",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "staged_num_accepted_tokens": TensorSpec(
            description="The tokens each row accepted at its last step, 1 for a padding row (the builder's "
            "num_accepted_tokens).",
            shape=("n_reqs",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3KdaSpecMetaReference(),
    baseline=KimiK3KdaSpecMetaBaseline(),
)

CONTRACTS = (KIMI_K3_KDA_SPEC_META,)
