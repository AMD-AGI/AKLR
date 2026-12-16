# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1-Flash compress-ratio-2 KV source (layers 2, 8 and 14: its own compressor, compressed cache and
index keys) on one rank of the TP group, as vLLM's mono decode runs it on a verify step (``DSV41MonoLayer.forward``
with ``select``, ``models/deepseek_v41/amd/mono_decode.py``): deepseek_v41_mono_index_layer with the compressor
(``fused_save_compress_norm``) and the index keys' write (``rocm_mxfp4_indexer_k_store``) before the selection.

vLLM's tensors are its own: the compressor's ring (``CompressorStateCache``) and its slots, the compressed cache's
and the index cache's pages and block tables; the selection is dense (no candidate blocks)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    RingSlotsDistribution,
    StridedPages,
    ToleranceBound,
    VerifyBatchDistribution,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.baseline import CompressIndexLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.reference import (
    INDEX_PAGE,
    MAX_KEYS,
    RING,
    CompressIndexLayerReference,
)
from aklr.plugins.vllm.models.deepseek_v41.index_layer.contract import DEEPSEEK_V41_MONO_INDEX_LAYER
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import HIDDEN

__all__ = ["CONTRACTS", "DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER"]

_INDEX = DEEPSEEK_V41_MONO_INDEX_LAYER
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_POOLS = ("swa_cache", "comp_cache", "index_k", "comp_state")
# positions whose groups the caches and the rotary table hold
_CONTEXT = "min(min(n_positions, 2 * n_index_blocks * index_page), 2 * n_table_blocks * comp_page)"


def _written(name, spec, description=None):
    """A pool the launch writes in place, one view of vLLM's KV buffer with the other pools: the reference's check
    decodes what the rows wrote and compares their values, every other byte exactly."""
    update = {
        "mutable": True,
        "error_bounds": ((None, _EXACT),),
        "same_buffer_as": tuple(p for p in _POOLS if p != name),
    }
    if description is not None:
        update["description"] = description
    return spec.model_copy(update=update)


def _weight(description, shape, distribution=_FINITE):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=_BF16,
        distribution=distribution,
        lifetime="weight",
        shared=True,
    )


_INPUTS = {n: s for n, s in _INDEX.inputs.items() if n != "candidates"}
_INPUTS |= {
    "positions": _INPUTS["positions"].model_copy(
        update={
            "description": (
                "Each row's position, consecutive: row t at the first row's p + t (one request's verify step). A row "
                "at p sees (p + 1) // 2 index keys and compressed rows."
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
    "swa_cache": _written("swa_cache", _INPUTS["swa_cache"]),
    "comp_cache": _written(
        "comp_cache",
        _INPUTS["comp_cache"],
        "This layer's compressed cache, as swa_cache's: the step's closed groups' records written.",
    ),
    "index_k": _written(
        "index_k",
        _INPUTS["index_k"],
        _INPUTS["index_k"].description + " The step's closed groups' keys written.",
    ),
    "index_block_table": _INPUTS["index_block_table"].model_copy(
        update={
            "description": (
                "The request's index blocks, distinct: key i of a row is page index_block_table[0, i // index_page], "
                "entry i % index_page."
            ),
            "distribution": ((None, IntRangeDistribution(lo=0, hi="n_index_pages - 1", distinct=True)),),
        }
    ),
    "comp_wkv_gate": _weight(
        "The compressor's fused_wkv_wgate: 512 kv rows, then 512 score rows, over the layer input.",
        (1024, HIDDEN),
        LecunNormalDistribution(fan_in=HIDDEN),
    ),
    "comp_norm_weight": _weight("The compressor's RMSNorm weight.", (512,)),
    "comp_state": _written(
        "comp_state",
        TensorSpec(
            description=(
                f"The compressor's ring (vLLM's CompressorStateCache): pages of {RING} float32 rows, a row a "
                "position's raw kv then score projection."
            ),
            shape=("n_state_pages", RING, 1, 1024),
            dtype=_FP32,
            distribution=_FINITE,
            shared=True,
        ),
    ),
    "comp_state_slots": TensorSpec(
        description=(
            f"Each row's ring slot (vLLM's state slot mapping): {RING} b + position % {RING} of its request's ring "
            "page b."
        ),
        shape=("n_tokens",),
        dtype=_I64,
        distribution=RingSlotsDistribution(blocks="n_state_pages", ring=RING),
        shared=True,
    ),
    "index_wk": _weight(
        "The indexer's wk: an index key's 128 rows over the compressed latent.",
        (128, 512),
        LecunNormalDistribution(fan_in=512),
    ),
    "index_k_norm_weight": _weight("The indexer's k_norm weight.", (128,)),
}

DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER = OpContract(
    contract_id="deepseek_v41_mono_compress_index_layer@1.0",
    description=(
        "A DeepSeek-V4.1-Flash KV source of compress ratio 2 on one rank of the TP group, in one launch, as vLLM's "
        "mono decode runs it on one request's verify step: deepseek_v41_mono_index_layer (ratio 2, dense) with the "
        "step's compressed rows and index keys written first. The compressor: each row's kv_score = the layer input "
        "(bf16) through comp_wkv_gate in f32, its kv then score halves; the row's raw kv_score into its ring slot. "
        "A row at an odd position p closes group p // 2 with the row before it: the first row with ring row (s - 1) "
        f"% {RING} of its slot s's page, as read before the step's writes (pooled = (kv_p w_p + kv_c w_c) / (w_p + "
        "w_c), w = exp(score less the pair's elementwise max)), any other with the step's row before it (pooled = "
        "the kvs weighted by the scores' softmax over the pair); latent = RMSNorm(pooled, eps 1e-20) by "
        "comp_norm_weight, to bf16. Unless the row is a pad (slot -1), the latent's V4 record (its rope dims turned "
        "GPT-J style at position 2 (p // 2)) goes into comp_cache at compressed slot comp_block_table[token_to_req, "
        "i // comp_page] * comp_page + i % comp_page, i = p // 2; its index key, k = bf16(latent index_wk^T), "
        "k_norm (RMSNorm eps 1e-20 by index_k_norm_weight) to bf16, dims 64.. turned at position 2 (p // 2), each "
        "product sum to bf16, in aiter's one-step MXFP4 (as the index query), goes into index_k at entry i of the "
        "request's index blocks. Then the index layer's selection over keys 0 .. (p + 1) // 2 - 1 of each row (every "
        "key, in order, where they are 512 or fewer) and the layer's attention on the updated compressed cache."
    ),
    op_type="compress_index_layer",
    axes={
        **_INDEX.axes,
        "index_page": axis("Keys an index-K page.", INDEX_PAGE, INDEX_PAGE),
        "n_index_blocks": axis(
            f"Index blocks the request's table row holds: at least its keys', at most {MAX_KEYS}'s.",
            1,
            MAX_KEYS // INDEX_PAGE,
            is_var=True,
            any_size=True,
        ),
        "n_state_pages": axis(
            f"Pages of the compressor's ring, {RING} rows each.", 2, 2**20, is_var=True, any_size=True
        ),
    },
    attrs=_INDEX.attrs,
    constraints=(*_INDEX.constraints, "n_index_blocks <= n_index_pages"),
    inputs=_INPUTS,
    outputs=_INDEX.outputs,
    # the index layer's, the ring's pages a block apart as well
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": _INDEX.layout_variants.by_name["row_major"],
            **{
                name: LayoutVariant(
                    layouts={**_INDEX.layout_variants.by_name[name].layouts, "comp_state": StridedPages()},
                    detect_facts=_INDEX.layout_variants.by_name[name].detect_facts,
                )
                for name in ("moe_shuffled", "preshuffled")
            },
        }
    ),
    compare=_INDEX.compare,
    ranks="tp_size",
    reference=CompressIndexLayerReference(),
    baseline=CompressIndexLayerBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER,)
