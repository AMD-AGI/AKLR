# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1-Flash index consumer (layers 24, 28, 32 and 36: compress ratio 1, its index keys and the candidate
blocks those of an earlier layer, without a compressor of its own) on one rank of the TP group, as vLLM's mono decode
runs it on a verify step (``DSV41MonoLayer.forward`` with ``select``, ``models/deepseek_v41/amd/mono_decode.py``):
deepseek_v41_mono_layer with the indexer's query and top-512 selection between its front and its attention.

vLLM's tensors are its own: the index keys as aiter's MXFP4 cache pages (``rocm_paged_mxfp4_indexer``), the request's
index block table, the candidate blocks the earlier layer selected (``candidate_block_buffer``), and the selection as
vLLM's ``topk_indices_buffer`` rows: compressed positions, local to the request, in any order."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    IntRangeDistribution,
    LecunNormalDistribution,
    Mxfp4IndexKCacheDistribution,
    Preshuffle,
    StridedPages,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.deepseek_v41.index_layer.baseline import IndexLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.index_layer.reference import (
    CANDIDATE_BLOCK,
    CANDIDATES,
    DENSE_KEYS,
    INDEX_DIM,
    INDEX_HEADS,
    MAX_KEYS,
    ROWS,
    IndexLayerReference,
)
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.contract import DEEPSEEK_V41_MONO_LAYER
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import HIDDEN, Q_RANK, TOPK

__all__ = ["CONTRACTS", "DEEPSEEK_V41_MONO_INDEX_LAYER"]

_MONO = DEEPSEEK_V41_MONO_LAYER
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_U8 = DTypeSpec(any_of=(DType.UINT8,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_KEY_BYTES = INDEX_DIM // 2 + INDEX_DIM // 32


def _shared(description, shape, dtype, distribution, *, weight=False):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        shared=True,
    )


# the mono layer's inputs but its top-k (this layer's output), its compressed pool, which it always reads, and aux
_LAYER_INPUTS = {
    name: spec
    for name, spec in _MONO.inputs.items()
    if name not in ("topk_indices", "comp_cache", "comp_block_table", "aux")
}
_INDEX_INPUTS = {
    # vLLM's: the index keys' pages are blocks of the same buffer as both pools'
    "swa_cache": _MONO.inputs["swa_cache"].model_copy(update={"same_buffer_as": ("comp_cache", "index_k")}),
    "positions": _MONO.inputs["positions"].model_copy(
        update={
            "description": "Each row's position p: it sees keys 0 .. p of the index plane and compressed rows.",
            "distribution": (
                (
                    None,
                    IntRangeDistribution(
                        lo=0,
                        hi="min(min(n_positions, n_index_blocks * index_page), n_table_blocks * comp_page) - 1",
                    ),
                ),
            ),
        }
    ),
    "comp_cache": _MONO.inputs["comp_cache"].model_copy(update={"present_when": None}),
    "comp_block_table": _shared(
        "Each request's compressed blocks: the pages of comp_cache.",
        ("n_requests", "n_table_blocks"),
        _I32,
        IntRangeDistribution(lo=0, hi="n_comp_pages - 1"),
    ),
    "index_wqb": _shared(
        "The indexer's wq_b: each index head's 128 rows over q_norm's output.",
        (INDEX_HEADS * INDEX_DIM, Q_RANK),
        _FP8,
        LecunNormalDistribution(fan_in=Q_RANK),
        weight=True,
    ),
    "index_wqb_scale": _shared(
        "Its E8M0 scale code per 32 x 32 block.",
        (INDEX_HEADS * INDEX_DIM // 32, Q_RANK // 32),
        _U8,
        _MONO.inputs["wqb_scale"].distribution,
        weight=True,
    ),
    "index_weights_proj": _shared(
        "The indexer's weights_proj: a row an index head over the layer input.",
        (INDEX_HEADS, HIDDEN),
        _BF16,
        LecunNormalDistribution(fan_in=HIDDEN),
        weight=True,
    ),
    "index_k": TensorSpec(
        description=(
            "The index keys of the earlier layer (its compressed rows'), aiter's MXFP4 cache pages of index_page keys: "
            "a page's keys' 128 E2M1 values two a byte, 32 keys a run, a run chunk g's 16 B of its 32 keys in turn "
            "(key e's at page byte (e // 32) * 2048 + g * 512 + (e % 32) * 16), then their E8M0 codes (key e's code of "
            "dims 32 s .. 32 s + 31 at index_page * 64 + (e // 32) * 128 + (s % 2) * 64 + (e % 32) * 2 + s // 2)."
        ),
        shape=("n_index_pages", "index_page", 1, _KEY_BYTES),
        dtype=_U8,
        distribution=Mxfp4IndexKCacheDistribution(),
        shared=True,
    ),
    "index_block_table": _shared(
        "The request's index blocks: key i of a row is page index_block_table[0, i // index_page], entry i % "
        "index_page.",
        (1, "n_index_blocks"),
        _I32,
        IntRangeDistribution(lo=0, hi="n_index_pages - 1"),
    ),
    "candidates": _shared(
        f"Each row's candidate blocks of {CANDIDATE_BLOCK} keys, the earlier layer's top-{CANDIDATES} by its block "
        f"scores, distinct, in any order: a row seeing more than {DENSE_KEYS} keys scores those blocks' alone; ids "
        "past its keys are none.",
        ("n_tokens", CANDIDATES),
        _I32,
        IntRangeDistribution(lo=0, hi=MAX_KEYS // CANDIDATE_BLOCK - 1, distinct=True),
    ),
}

DEEPSEEK_V41_MONO_INDEX_LAYER = OpContract(
    contract_id="deepseek_v41_mono_index_layer@1.0",
    description=(
        "A DeepSeek-V4.1-Flash index consumer (compress ratio 1, its index keys and candidate blocks an earlier "
        "layer's) on one rank of the TP group, in one launch, as vLLM's mono decode runs it on one request's verify "
        "step: deepseek_v41_mono_layer (ratio 1) with each row's top-k selected in it. Between its front and its "
        "attention, each row's index query: wq_b's q_norm output in MXFP8 through the indexer's wq_b to bf16, 32 "
        "heads of 128, dims 64.. turned GPT-J style at the row's position (cos_sin) to bf16, in MXFP4 (a 32-group's "
        "E8M0 code e = the ceiling exponent of max(amax, 6 2^-126) / 6, each value's E2M1 code of value 2^(127 - e), "
        "round to nearest even, saturating); its head weights weights_proj(layer input) to bf16 times 2^-6. A row at "
        "position p sees keys 0 .. p (p + 1 of them; with more than "
        f"{DENSE_KEYS}, only its candidate blocks' keys), each scored sum over heads of relu(q_h . k) w_h on the "
        f"decoded MXFP4 values; its top-{TOPK} keys by score (every key, in order, where it sees {TOPK} or fewer) go "
        "into topk_indices, -1 past them, and its attention reads them as deepseek_v41_mono_layer reads a row's top-k. "
        "The hand-offs to and from the layers around it (x_partial, out_partial, shard_in, shard_out) are "
        "deepseek_v41_mono_layer's."
    ),
    op_type="index_layer",
    axes={
        **_MONO.axes,
        "n_tokens": axis("Rows in this call: one request's verify step.", 1, ROWS, is_var=True),
        "n_index_pages": axis("Pages of the index-K cache.", 1, 2**24, is_var=True, any_size=True),
        "index_page": axis("Keys an index-K page.", 128, 128),
        "n_index_blocks": axis(
            f"Index blocks the request's table row holds: at least its keys', at most {MAX_KEYS}'s.",
            1,
            MAX_KEYS // 128,
            is_var=True,
            any_size=True,
        ),
    },
    attrs={
        "fold": _MONO.attrs["fold"],
        "rows_per_request": attr(
            "The step's rows, one request's (DSpark's five drafts and the bonus row): they share its index block "
            "table.",
            ROWS,
            default=ROWS,
            param_name="rows_per_request",
        ),
        "topk": _MONO.attrs["topk"],
        "tp_size": _MONO.attrs["tp_size"],
    },
    constraints=(
        *(c for c in _MONO.constraints if "ratio" not in c),
        "n_tokens == rows_per_request",
    ),
    inputs={**_LAYER_INPUTS, **_INDEX_INPUTS},
    outputs={
        **_MONO.outputs,
        "topk_indices": TensorSpec(
            description=(
                f"Each row's top-{TOPK} keys (compressed positions) in any order, -1 past them: vLLM's "
                "topk_indices_buffer rows."
            ),
            shape=("n_tokens", TOPK),
            dtype=_I32,
            # exact as a set; a near tie's any keys scoring that close (the reference's check)
            error_bounds=_EXACT,
        ),
    },
    # row_major, or vLLM's (moe_shuffled): the dense linears row-major but the indexer's wq_b, (16, 16)-preshuffled
    # as its MXFP8 linear keeps it, the routed experts as deepseek_v41_mono_layer's moe_shuffled, every pool's pages a
    # block apart; or moe_shuffled's with wqkv, wq_b and wo_b preshuffled too (deepseek_v41_mono_layer's preshuffled)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": _MONO.layout_variants.by_name["row_major"],
            **{
                name: LayoutVariant(
                    layouts={
                        **_MONO.layout_variants.by_name[name].layouts,
                        "index_k": StridedPages(),
                        "index_wqb": Preshuffle(tile=(16, 16)),
                    },
                    detect_facts=(LayoutFact(location="arg", name="layout", expected_value=name),),
                )
                for name in ("moe_shuffled", "preshuffled")
            },
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=IndexLayerReference(),
    baseline=IndexLayerBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_MONO_INDEX_LAYER,)
