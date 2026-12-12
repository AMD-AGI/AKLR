# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode under decode context parallelism (DCP) from the layer's normalized q_a rows to what its
top-k merge and its sparse attention read (``models/kimi_k3/amd/dsa.py``, ``_ms_q`` and ``_ms_indexer``): every rank
of the DCP group projects its own 12 heads of the query (q_b_proj), every rank gathers all of the group's heads and
absorbs W_UK into their q_nope (``akr_dsa.qgather``: the latent query the sparse MLA attends with), and every rank
runs its index of the step on its own keys: the index query's projection (wq_index), its MXFP4 quantization, the
step's keys stored into the index cache, each row's scores of its sequence's keys and its top-k keys with their
scores (``_fp4_indexer``). vLLM's Kimi-K3.1 image runs them as three launches, the last two on the layer's auxiliary
stream: amd_kernels' ``dcp8_q_bproj_wuk_gather``, aiter's GEMM, and the indexer (AKLR's
``kimi_k3_fp4_indexer_decode`` where its route takes the step). This op is the three in one call, on one stream.

The index's operands and outputs are ``kimi_k3_fp4_indexer_decode``'s, its query the op's own projection. The op
also returns that query as it scored it, in MXFP4: a kernel sums the projection in float32, in an order of its own,
and where its bf16 rounding lands on another value than the reference's, a value can take another E2M1 code, or its
whole group of 32 another scale, which moves every score of the row by far more than a float32 sum's rounding. No
bound on the scores against the reference's own then holds every such row and still tells a wrong kernel from a
right one: on 6,000 rows of this contract's draws a float32 model of a kernel's sums gave 5 rows whose query took
another code in one or two values (none another scale); those rows' scores were at 37 dB to 65 dB of the
reference's, every other row's were its bits. So the reference's check holds the returned query to the reference's
projection (within what a float32 sum of its products can round to), and the scores and the top-k to that op's
reference on the returned query, at that op's own tolerance (``reference``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    SqnrBound,
    StridedRows,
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
from aklr.plugins.vllm.models.kimi_k3.dsa_mid.baseline import KimiK3DsaMidBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_mid.reference import (
    INDEX_HEADS,
    KV_LORA_RANK,
    LOCAL_HEADS,
    NOPE_DIM,
    Q_LORA_RANK,
    ROPE_DIM,
    W_UK_TILES,
    KimiK3DsaMidReference,
)
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import KIMI_K3_FP4_INDEXER_DECODE
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import (
    HEAD_DIM,
    KEYS_PER_PAGE,
    MXFP4_GROUP,
)

__all__ = ["CONTRACTS", "KIMI_K3_DSA_MID"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_INDEX = KIMI_K3_FP4_INDEXER_DECODE
_Q_DIM = NOPE_DIM + ROPE_DIM
_GROUPS = HEAD_DIM // MXFP4_GROUP
# the latent query against the reference's: both round each of two sums to bf16, and a float32 sum lands, a few
# times in a hundred thousand, on another bf16 value than the exact sum. Measured on this contract's draws: a float32
# model of a kernel's sums (the K a quarter at a time) is at 73.6 dB or better over 600 draws of 10 rows of a rank's
# 12 heads and at 77 dB to 94 dB over the whole of q_lat at 14 steps of 1 to 16 rows; the committed kernel's own
# source, run lane by lane on the CPU, at 82 dB or better over 33 launches. The bound sits under the least of them
# with room for an MFMA's own order on the device; the reference's check also holds every element to the values it
# can round to
_Q_LAT = SqnrBound(min_sqnr_db=66.0)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_DSA_MID = OpContract(
    contract_id="kimi_k3_dsa_mid@1.0",
    description=(
        "Every rank r of the DCP group calls the op once, with its own inputs. Rank r's q = bf16(q_c @ "
        f"q_b_weight^T) is its {LOCAL_HEADS} heads' {NOPE_DIM} q_nope and {ROPE_DIM} q_pe columns, head by head; "
        f"head h of the group is rank h // {LOCAL_HEADS}'s head h % {LOCAL_HEADS}. Rank d's q_lat[row, h] is "
        f"[bf16(q_nope @ W_UK[h]) | q_pe] of that head's q, with rank d's W_UK: w_uk is W_UK transposed "
        f"([head, {NOPE_DIM}, {KV_LORA_RANK}]) in amd_kernels' packed order, element [h, c, t, s, k, r, e] the "
        "weight of q_nope column 32 s + 8 k + e and latent column 64 c + 32 (t // 2) + 8 (r // 4) + 4 (t % 2) + "
        f"r % 4. The index is the calling rank's own: its query bf16(q_c @ wq_weight^T), {INDEX_HEADS} heads of "
        f"{HEAD_DIM} values, is quantized to MXFP4 as vLLM's _quantize does (kimi_k3_fp4_indexer_decode_prep@1.0's "
        f"rule); q_payload[row, h] holds head h's E2M1 values, its {_GROUPS} groups of {MXFP4_GROUP} in turn, and "
        "q_scales[row, g, h] its group g's E8M0 scale byte. cache, indices and scores are "
        "kimi_k3_fp4_indexer_decode@1.0's of that query and the call's keys, slots, weights, cache, block_table, "
        "row_ends and weight_scale: the step's keys stored, then each row's scores of its sequence's keys and its "
        "top-k keys with their scores. Each projection is a float32 sum of its products, rounded once to bf16: "
        "a sum within 2^-17 of the sum of its products' magnitudes of the exact one is the op's (no product more "
        "than 128 additions deep), so a value of q or of the index query is a bf16 value such a sum rounds to: "
        "the exact sum's, or for a sum that close to the middle of two bf16 values the other (a value near zero "
        "a few steps from it); q_lat is what such a q and such a sum round to, q_payload and q_scales the "
        "quantization of such an index query, and indices and scores are those of the q_payload and q_scales "
        "returned."
    ),
    op_type="dsa_mid",
    axes={
        "n_rows": axis("Decode rows of the step, the same on every rank.", 1, 16, is_var=True),
        "n_seqs": axis("Sequences (requests) of the step, each of n_rows / n_seqs rows.", 1, 16, is_var=True),
        "n_keys": axis("Keys the step stores: one per token of vLLM's slot mapping.", 1, 16, is_var=True),
        "n_heads": axis(
            f"Heads of the DCP group, {LOCAL_HEADS} a rank.",
            LOCAL_HEADS,
            8 * LOCAL_HEADS,
            multiple_of=LOCAL_HEADS,
        ),
        "topk": _INDEX.axes["topk"],
        "n_pages": _INDEX.axes["n_pages"],
        "n_table_pages": _INDEX.axes["n_table_pages"],
    },
    constraints=(
        f"n_heads == {LOCAL_HEADS} * dcp_size",
        "n_rows % n_seqs == 0",
        "n_keys <= n_rows",
        f"n_keys <= {KEYS_PER_PAGE} * n_pages",
    ),
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, 1, default=8, param_name="dcp_size", abbrev="dcp"),
    },
    inputs={
        "q_c": TensorSpec(
            description="Each row's normalized q_a (q_a_layernorm's output), the same on every rank in a server.",
            shape=("n_rows", Q_LORA_RANK),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "q_b_weight": TensorSpec(
            description=f"q_b_proj's weight of this rank's {LOCAL_HEADS} heads, a row a q column.",
            shape=(LOCAL_HEADS * _Q_DIM, Q_LORA_RANK),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=Q_LORA_RANK),
            lifetime="weight",
        ),
        "w_uk": TensorSpec(
            description=(
                "W_UK of every head of the group, transposed and packed as amd_kernels' query gather reads it "
                "(pack_w_uk), as every rank holds it."
            ),
            shape=("n_heads", *W_UK_TILES),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=NOPE_DIM),
            lifetime="weight",
        ),
        "wq_weight": TensorSpec(
            description="wq_index's weight, a row a value of an index head.",
            shape=(INDEX_HEADS * HEAD_DIM, Q_LORA_RANK),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=Q_LORA_RANK),
            lifetime="weight",
        ),
        "keys": _INDEX.inputs["keys"],
        "slots": _INDEX.inputs["slots"],
        "weights": TensorSpec(
            description="Each row's head weights, wv_index's output.",
            shape=("n_rows", INDEX_HEADS),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "cache": _INDEX.inputs["cache"],
        "block_table": _INDEX.inputs["block_table"],
        "row_ends": _INDEX.inputs["row_ends"],
        "weight_scale": _INDEX.inputs["weight_scale"],
    },
    outputs={
        "q_lat": TensorSpec(
            description=(
                f"Each row's query of every head of the group: {KV_LORA_RANK} latent then {ROPE_DIM} rope columns."
            ),
            shape=("n_rows", "n_heads", KV_LORA_RANK + ROPE_DIM),
            dtype=_BF16,
            error_bounds=_Q_LAT,
        ),
        "q_payload": TensorSpec(
            description="Each row's index query heads' E2M1 values, a head's 64 bytes its four groups in turn.",
            shape=("n_rows", INDEX_HEADS, HEAD_DIM // 2),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            # exact once the reference's check has taken a query within the projection's tolerance for the
            # reference's
            error_bounds=_EXACT,
        ),
        "q_scales": TensorSpec(
            description="Each row's index query heads' E8M0 scale bytes, a group's heads in turn, a word each.",
            shape=("n_rows", _GROUPS, INDEX_HEADS),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            error_bounds=_EXACT,
        ),
        "indices": _INDEX.outputs["indices"],
        "scores": _INDEX.outputs["scores"],
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: each page of the index cache a dense run of the merged MLA cache's block
            "strided_rows": LayoutVariant(
                layouts={"cache": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="dcp_size",
    reference=KimiK3DsaMidReference(),
    baseline=KimiK3DsaMidBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_MID,)
