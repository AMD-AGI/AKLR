# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's candidate source (layer 20: compress ratio 1, its own compressor and index keys, and the
candidate pool the index consumers after it score) on one rank of the TP group, as vLLM's mono decode runs it on a
verify step (``DSV41MonoLayer.forward`` with ``select``, ``models/deepseek_v41/amd/mono_decode.py``):
deepseek_v41_mono_compress_index_layer at ratio 1, each row's candidate blocks written by its selection.

vLLM's tensors are its own: the compressed cache's and the index cache's pages and block tables, and the pool as
``candidate_block_buffer`` rows (``candidate_write``: aiter's MQA logits' block scores, then its top-2048)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    IntRangeDistribution,
    LecunNormalDistribution,
    ToleranceBound,
    VerifyBatchDistribution,
)
from aklr.core.contract.spec import DTypeSpec, TensorSpec, axis
from aklr.plugins.vllm.models.deepseek_v41.candidate_layer.baseline import CandidateLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.candidate_layer.reference import (
    CANDIDATE_BLOCK,
    CANDIDATES,
    INDEX_PAGE,
    MAX_KEYS,
    CandidateLayerReference,
)
from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.contract import (
    DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER,
    _weight,
)
from aklr.plugins.vllm.models.deepseek_v41.index_layer.contract import DEEPSEEK_V41_MONO_INDEX_LAYER
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import HIDDEN

__all__ = ["CONTRACTS", "DEEPSEEK_V41_MONO_CANDIDATE_LAYER"]

_SOURCE = DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER
_INDEX = DEEPSEEK_V41_MONO_INDEX_LAYER
# positions whose keys the caches and the rotary table hold
_CONTEXT = "min(min(n_positions, n_index_blocks * index_page), n_table_blocks * comp_page)"

_INPUTS = {
    n: s.model_copy(update={"same_buffer_as": tuple(b for b in s.same_buffer_as if b != "comp_state")})
    if getattr(s, "same_buffer_as", None)
    else s
    for n, s in _SOURCE.inputs.items()
    if n not in ("comp_state", "comp_state_slots")
}
_INPUTS |= {
    "positions": _INPUTS["positions"].model_copy(
        update={
            "description": (
                "Each row's position, consecutive: row t at the first row's p + t (one request's verify step). A row "
                "at p sees p + 1 index keys and compressed rows."
            ),
            "distribution": (
                (
                    None,
                    VerifyBatchDistribution(
                        field="positions", requests=1, steps="n_tokens", context=_CONTEXT, kv_slots=_CONTEXT
                    ),
                ),
            ),
        }
    ),
    "comp_wkv_gate": _weight(
        "The compressor's fused_wkv_wgate at ratio 1: wkv alone, 512 rows over the layer input.",
        (512, HIDDEN),
        LecunNormalDistribution(fan_in=HIDDEN),
    ),
    "candidates": TensorSpec(
        description=(
            f"vLLM's candidate_block_buffer rows: each row's candidate blocks of {CANDIDATE_BLOCK} keys, written by "
            "the launch."
        ),
        shape=("n_tokens", CANDIDATES),
        dtype=DTypeSpec(any_of=(DType.INT32,)),
        distribution=IntRangeDistribution(lo=-1, hi=MAX_KEYS // CANDIDATE_BLOCK - 1),
        shared=True,
        mutable=True,
        # the reference's check: exact where a row has CANDIDATES blocks or fewer, else a set within near ties
        error_bounds=((None, ToleranceBound(absolute_tolerance=0, relative_tolerance=0)),),
    ),
}

DEEPSEEK_V41_MONO_CANDIDATE_LAYER = OpContract(
    contract_id="deepseek_v41_mono_candidate_layer@1.0",
    description=(
        "DeepSeek-V4.1-Flash's candidate source (compress ratio 1, its own compressor and index keys) on one rank of "
        "the TP group, in one launch, as vLLM's mono decode runs it on one request's verify step: "
        "deepseek_v41_mono_compress_index_layer at ratio 1. The compressor: each row's kv = the layer input (bf16) "
        "through comp_wkv_gate (wkv alone) in f32, unpooled; unless the row is a pad (slot -1), latent = "
        "RMSNorm(kv, eps 1e-20) by comp_norm_weight to bf16, its V4 record (rope dims turned at the row's position "
        "p) into comp_cache at compressed slot comp_block_table[token_to_req, p // comp_page] * comp_page + p % "
        "comp_page, its index key (as deepseek_v41_mono_compress_index_layer's, turned at p) into index_k at entry p "
        "of the request's index blocks. Then each row's selection over keys 0 .. p, dense, and the layer's attention "
        f"on it. Each row's candidate blocks (key i in block i // {CANDIDATE_BLOCK}) go into candidates: with "
        f"{CANDIDATES} blocks or fewer, every block in order, -1 past them; else the {CANDIDATES} blocks of the "
        "highest score (the max of their keys' index scores), its newest block always among them, in any order."
    ),
    op_type="candidate_layer",
    axes={
        **{n: a for n, a in _SOURCE.axes.items() if n != "n_state_pages"},
        "index_page": axis("Keys an index-K page.", INDEX_PAGE, INDEX_PAGE),
        "n_index_blocks": axis(
            f"Index blocks the request's table row holds: at least its keys', at most {MAX_KEYS}'s.",
            1,
            MAX_KEYS // INDEX_PAGE,
            is_var=True,
            any_size=True,
        ),
    },
    attrs=_SOURCE.attrs,
    constraints=(*_SOURCE.constraints, "comp_page == index_page"),
    inputs=_INPUTS,
    outputs=_SOURCE.outputs,
    layout_variants=_INDEX.layout_variants,
    compare=_SOURCE.compare,
    ranks="tp_size",
    reference=CandidateLayerReference(),
    baseline=CandidateLayerBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_MONO_CANDIDATE_LAYER,)
