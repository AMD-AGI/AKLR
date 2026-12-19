# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA indexer's preparation in sglang's Indexer on HIP (srt/layers/attention/dsa/
dsa_indexer.py): the query heads and the key it scores with, before the scores. The key
goes into the layer's index-K cache; the scores and their top-k stay on sglang."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.dsa_indexer.baseline import (
    DsaIndexerKeyPrepareBaseline,
    DsaIndexerNopeTailBaseline,
    DsaIndexerPrepareBaseline,
    DsaIndexerPrepareFp8Baseline,
    DsaKpoolIndexerPrepareBaseline,
)
from aklr.plugins.sglang.layers.dsa_indexer.reference import (
    FP8_MAX,
    HEAD_DIM,
    PAGE_SIZE,
    ROPE_DIM,
    SCALE_FLOOR,
    DsaIndexerKeyPrepareReference,
    DsaIndexerNopeTailReference,
    DsaIndexerPrepareFp8Reference,
    DsaIndexerPrepareReference,
    DsaKpoolIndexerPrepareReference,
)

__all__ = [
    "CONTRACTS",
    "DSA_INDEXER_KEY_PREPARE",
    "DSA_INDEXER_NOPE_TAIL",
    "DSA_INDEXER_PREPARE",
    "DSA_INDEXER_PREPARE_FP8",
    "DSA_KPOOL_INDEXER_PREPARE",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# The var axes' bounds: pages of an index-K pool, rows of a rotary table
_MAX_PAGES = 2**24
_MAX_POSITIONS = 2**24

# The bounds, from fp32 emulations of sglang's path and of the kernels' split-K sums at GLM-5.2's
# shapes (1 to 256 tokens with 30 input sets each, 1024 and 4096 with 4), against an exact
# reference (the float32 one sums in one more such order): the projections' other summation
# order rounds a few values to the next bf16, so a few fp8 values sit one fp8 step from the
# reference's, and a few rows (2 of 3.4e6 query heads,
# none of 1.1e5 keys) have their amax cross a power of two times 448, the fp8 scale then twice
# or half the reference's and the values half or twice. The query side takes SQNR, which admits
# such a row: one of a token's 32 heads leaves 15 dB, and the emulations stay at 43 dB or more.
# References broken on purpose (no or NeoX RoPE, cos and sin swapped, the position one off, no
# Hadamard transform or its 128^-0.5, a scale not a power of two, n_heads^-0.5, the scale or
# 128^-0.5 left out of head_weights) come to 10 dB or less on q_fp8 or 9 dB on head_weights.
_QUERY_BOUND = SqnrBound(min_sqnr_db=12.0)
_WEIGHTS_BOUND = SqnrBound(min_sqnr_db=10.0)
# The cache is bounded per byte, so that a scale's bytes count as much as a key's: one fp8 step
# (0.125 of a value) and 2 below a row's largest values (a few one-ulp bf16 differences summed
# by the Hadamard transform). The emulations meet it everywhere; a key missing, not
# preshuffled, without LayerNorm or its bias, or at twice its scale, and a scale not stored,
# fail it. A key at a scale step, its scale twice or half the reference's and its values half or
# twice, passes: the references' check restates it at the reference's scale (the bench's kernels
# on MI355X had such keys at 6144 and 12288 tokens, 1.5e-4 of the cache, which the emulations
# above did not). A scale stored at exactly twice the one its values were divided by is not seen
# (its fp32 bytes differ in a sign bit of fp8 zero and at most one fp8 step).
_CACHE_BOUND = ToleranceBound(absolute_tolerance=2.0, relative_tolerance=0.125 + 2**-3)
# The cache's bytes before the call: 64 to 256, far from a stored scale's bytes (0, 0, 0 and
# about 1.5 as fp8 values), so that a scale that is not stored fails the bound
_UNWRITTEN = LogUniformDistribution(log2_lo=6, log2_hi=8)
# no_values has no element to compare
_EMPTY_BOUND = SqnrBound(min_sqnr_db=0.0)

_KEY_AXES = {
    "n_tokens": axis("Tokens in this call, padding rows included.", 1, 65536, is_var=True),
    "model_dim": axis("The hidden states' width: wk's and weights_proj's input.", 128, 16384),
    "n_positions": axis("Rows of the rotary tables.", 1, _MAX_POSITIONS, is_var=True, any_size=True),
    "n_pages": axis("Pages of the index-K cache.", 1, _MAX_PAGES, is_var=True, any_size=True),
}
# distinct slots: a token writes its own
_KEY_CONSTRAINTS = (f"n_tokens <= {PAGE_SIZE} * n_pages",)

_KEY_INPUTS = {
    "x": TensorSpec(
        description="Each token's hidden states, the layer's input.",
        shape=("n_tokens", "model_dim"),
        dtype=_BF16,
        distribution=_FINITE,
    ),
    "wk": TensorSpec(
        description="wk: the key's projection.",
        shape=(HEAD_DIM, "model_dim"),
        dtype=_BF16,
        distribution=LecunNormalDistribution(fan_in="model_dim"),
        lifetime="weight",
    ),
    "k_norm_weight": TensorSpec(
        description="k_norm's (LayerNorm) weight.",
        shape=(HEAD_DIM,),
        dtype=_BF16,
        distribution=_FINITE,
        lifetime="weight",
    ),
    "k_norm_bias": TensorSpec(
        description="k_norm's bias.",
        shape=(HEAD_DIM,),
        dtype=_BF16,
        distribution=_FINITE,
        lifetime="weight",
    ),
    "cos_cache": TensorSpec(
        description="The rotary cosines, a row per position and a column per RoPE pair.",
        shape=("n_positions", ROPE_DIM // 2),
        dtype=_BF16,
        distribution=_FINITE,
        lifetime="weight",
    ),
    "sin_cache": TensorSpec(
        description="The rotary sines, as cos_cache.",
        shape=("n_positions", ROPE_DIM // 2),
        dtype=_BF16,
        distribution=_FINITE,
        lifetime="weight",
    ),
    "positions": TensorSpec(
        description="Each token's position: its row of the rotary tables.",
        shape=("n_tokens",),
        dtype=_INT64,
        distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
    ),
    "out_cache_loc": TensorSpec(
        description=(
            f"Each token's slot of the index-K cache (page slot // {PAGE_SIZE}, key "
            f"slot % {PAGE_SIZE}), distinct but for sglang's graph padding rows, which all write "
            "slot 0, a slot no sequence reads."
        ),
        shape=("n_tokens",),
        dtype=_INT64,
        distribution=IntRangeDistribution(lo=0, hi=f"{PAGE_SIZE} * n_pages - 1", distinct=True),
    ),
    "index_k_cache": TensorSpec(
        description=(
            f"This layer's index-K cache, as sglang views it: pages of {PAGE_SIZE} keys, their "
            f"{HEAD_DIM} fp8 values in 16 x 16 tiles (16 keys by 16 values) and then their fp32 "
            "scales, each page's bytes compared as fp8 values. The tokens' keys are stored "
            "into it."
        ),
        shape=("n_pages", PAGE_SIZE, HEAD_DIM + 4),
        dtype=_FP8,
        distribution=_UNWRITTEN,
        mutable=True,
        error_bounds=_CACHE_BOUND,
    ),
    "k_norm_eps": ScalarSpec(
        description="k_norm's epsilon.",
        dtype=DType.FLOAT32,
        interval=(0.0, 1.0),
        default=1e-6,
    ),
}

_KEY_TEXT = (
    "Each token's key is LayerNorm(x wk^T) (k_norm_weight, k_norm_bias, k_norm_eps), its "
    f"first {ROPE_DIM} values turned by RoPE in interleaved pairs (2i, 2i + 1) by cos_cache "
    "and sin_cache at the token's position, then the Hadamard transform over its "
    f"{HEAD_DIM} values (Sylvester order) times {HEAD_DIM}^-0.5, each step rounded to bf16 as "
    "sglang rounds it; it is stored into index_k_cache at its out_cache_loc slot as fp8 "
    f"values at a scale of 2^ceil(log2(max(amax, {SCALE_FLOOR}) / {FP8_MAX:g})) of its values, "
    "and that scale in fp32."
)

DSA_INDEXER_PREPARE = OpContract(
    contract_id="dsa_indexer_prepare@1.0",
    description=(
        "sglang's DSA indexer before its scores on one rank (Indexer.forward_cuda on HIP, the "
        "Hadamard-rotated index-K format). Each query head is a head of q_lora wq_b^T, rounded "
        "to bf16, turned and transformed as the key, and quantized to q_fp8 at its own scale as "
        "the key is; its head weight is bf16(bf16(x weights_proj^T) * n_heads^-0.5) times that "
        f"scale times {HEAD_DIM}^-0.5. {_KEY_TEXT}"
    ),
    op_type="dsa_indexer",
    axes={
        **_KEY_AXES,
        "q_lora_rank": axis("q_lora's width: wq_b's input.", 128, 16384),
        "n_heads": axis("Indexer heads.", 1, 128),
        "index_cols": derived_axis("wq_b's rows: the heads side by side.", f"n_heads * {HEAD_DIM}"),
    },
    constraints=_KEY_CONSTRAINTS,
    inputs={
        "x": _KEY_INPUTS["x"],
        "q_lora": TensorSpec(
            description="Each token's query latent after q_a_layernorm: wq_b's input.",
            shape=("n_tokens", "q_lora_rank"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "wq_b": TensorSpec(
            description="wq_b: the query heads' projection, each head's rows in turn.",
            shape=("index_cols", "q_lora_rank"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="q_lora_rank"),
            lifetime="weight",
        ),
        "wk": _KEY_INPUTS["wk"],
        "weights_proj": TensorSpec(
            description="weights_proj: each head's weight, a row per head.",
            shape=("n_heads", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        **{n: s for n, s in _KEY_INPUTS.items() if n not in ("x", "wk")},
    },
    outputs={
        "q_fp8": TensorSpec(
            description="Each token's query heads, turned and transformed, in fp8 at their scales.",
            shape=("n_tokens", "n_heads", HEAD_DIM),
            dtype=_FP8,
            error_bounds=_QUERY_BOUND,
        ),
        "head_weights": TensorSpec(
            description="Each token's head weights, each with its head's fp8 scale folded in.",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=_WEIGHTS_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DsaIndexerPrepareReference(),
    baseline=DsaIndexerPrepareBaseline(),
)

DSA_INDEXER_KEY_PREPARE = OpContract(
    contract_id="dsa_indexer_key_prepare@1.0",
    description=(
        "sglang's DSA indexer's key-only path on one rank (Indexer._forward_cuda_k_only on HIP, "
        "the Hadamard-rotated index-K format), which stores the tokens' keys and computes no "
        f"query. {_KEY_TEXT}"
    ),
    op_type="dsa_indexer",
    axes=_KEY_AXES,
    constraints=_KEY_CONSTRAINTS,
    inputs=_KEY_INPUTS,
    outputs={
        "no_values": TensorSpec(
            description=(
                "No values: the op's one result is index_k_cache, and a contract declares an output."
            ),
            shape=(0,),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=_EMPTY_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DsaIndexerKeyPrepareReference(),
    baseline=DsaIndexerKeyPrepareBaseline(),
)

# The fp8 checkpoints' wq_b and wk: fp8 at a dequant scale per 128 x 128 block (sglang's
# block-fp8 linears), their inputs quantized per 128-wide group. It keeps the bounds above.
_BLOCK_SCALE = LogUniformDistribution(log2_lo=-3, log2_hi=0)
# The index-K cache's bytes that the kernels' 32-bit offsets address: larger pools stay on sglang.
_CACHE_BYTES = 2**31


def _shuffled_facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    return tuple(
        LayoutFact(location="tensor_attr", name=f"{w}.is_shuffled", expected_value=shuffled)
        for w in ("wq_b", "wk")
    )


_PREPARE_INPUTS = DSA_INDEXER_PREPARE.inputs

DSA_INDEXER_PREPARE_FP8 = OpContract(
    contract_id="dsa_indexer_prepare_fp8@1.0",
    description=(
        "dsa_indexer_prepare@1.0 on the fp8 checkpoints (Indexer.forward_cuda's standard path on "
        "HIP, the Hadamard-rotated index-K format): wq_b and wk are fp8 at wq_b_scale and "
        "wk_scale per 128 x 128 block, and q_lora and x are quantized per 128-wide group to fp8 "
        "at max(amax, 1e-10) / 448 before they are projected by them; weights_proj stays bf16. "
        "Each query head is a head of q_lora wq_b^T, rounded to bf16, turned and transformed as "
        "the key, and quantized to q_fp8 at its own scale as the key is; its head weight is "
        "bf16(bf16(x weights_proj^T) * n_heads^-0.5) times that scale times "
        f"{HEAD_DIM}^-0.5. {_KEY_TEXT}"
    ),
    op_type="dsa_indexer",
    axes={
        **_KEY_AXES,
        "model_dim": axis(
            "The hidden states' width: wk's and weights_proj's input.", 128, 16384, multiple_of=128
        ),
        "q_lora_rank": axis("q_lora's width: wq_b's input.", 128, 16384, multiple_of=128),
        "n_heads": axis("Indexer heads.", 1, 128),
        "index_cols": derived_axis("wq_b's rows: the heads side by side.", f"n_heads * {HEAD_DIM}"),
        "model_groups": derived_axis("128-wide groups of model_dim.", "model_dim // 128"),
        "q_groups": derived_axis("128-wide groups of q_lora_rank.", "q_lora_rank // 128"),
    },
    constraints=(*_KEY_CONSTRAINTS, f"n_pages * {PAGE_SIZE * (HEAD_DIM + 4)} < {_CACHE_BYTES}"),
    inputs={
        **{n: s for n, s in _PREPARE_INPUTS.items() if n != "k_norm_eps"},
        "wq_b": TensorSpec(
            description="wq_b: the query heads' projection in fp8, each head's rows in turn.",
            shape=("index_cols", "q_lora_rank"),
            dtype=_FP8,
            distribution=LecunNormalDistribution(fan_in="q_lora_rank"),
            lifetime="weight",
        ),
        "wk": TensorSpec(
            description="wk: the key's projection in fp8.",
            shape=(HEAD_DIM, "model_dim"),
            dtype=_FP8,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "wq_b_scale": TensorSpec(
            description="wq_b's dequant scale per 128 x 128 block (its weight_scale_inv): a row per head.",
            shape=("n_heads", "q_groups"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_BLOCK_SCALE,
            lifetime="weight",
        ),
        "wk_scale": TensorSpec(
            description="wk's dequant scale per 128 x 128 block (its weight_scale_inv).",
            shape=(1, "model_groups"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_BLOCK_SCALE,
            lifetime="weight",
        ),
        "k_norm_eps": _PREPARE_INPUTS["k_norm_eps"],
    },
    outputs=DSA_INDEXER_PREPARE.outputs,
    # row-major, or as sglang holds block-fp8 weights for aiter's preshuffled GEMM on gfx950:
    # shuffle_weight's 16 x 16 tiles, the scales as the checkpoint stores them. The baseline
    # shuffles row-major weights once, as sglang's loading does, where that GEMM reads them.
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_shuffled_facts(False)),
            "shuffled_16x16": LayoutVariant(
                layouts={"wq_b": Preshuffle(tile=(16, 16)), "wk": Preshuffle(tile=(16, 16))},
                detect_facts=_shuffled_facts(True),
            ),
        }
    ),
    reference=DsaIndexerPrepareFp8Reference(),
    baseline=DsaIndexerPrepareFp8Baseline(),
)

# The NoPE tail's inputs are its GEMMs' outputs, so no projection runs in another order: its query side and head
# weights come out as sglang's to the last bit but where a division or exp2 rounds otherwise, and its keys differ
# only where a kernel's LayerNorm sums in another order and rounds a value to the next bf16 (a few fp8 values one
# step off; the cache keeps _CACHE_BOUND). The bounds still fail a query or a weight at a wrong scale (a scale step
# is 6 dB) or without n_heads^-0.5 or HEAD_DIM^-0.5.
_NOPE_BOUND = SqnrBound(min_sqnr_db=40.0)

DSA_INDEXER_NOPE_TAIL = OpContract(
    contract_id="dsa_indexer_nope_tail@1.0",
    description=(
        "A NoPE DSA indexer's preparation after its GEMMs on one decode context parallel rank (Kimi-K3.1's "
        "RocmNoPEPrologue.forward on HIP, the plain index-K format, the cache sharded by token over the ranks). "
        "key_gate is the merged [wk | weights_proj] GEMM's output: a token's key, then its n_heads head gates. "
        "Each query head is quantized to q_fp8 at its own scale; its head weight is bf16(gate * n_heads^-0.5) "
        f"times that scale times {HEAD_DIM}^-0.5. A token's widened slot s is rank s % cp_world_size's, at its "
        "local slot s // cp_world_size: this rank's tokens' keys, LayerNorm(key) in float32 (k_norm_weight, "
        "k_norm_bias, k_norm_eps) rounded to bf16, are stored into index_k_cache at their local slots as fp8 values at a "
        f"scale of 2^ceil(log2(max(amax, {SCALE_FLOOR}) / {FP8_MAX:g})) of their values, and that scale in "
        "fp32; the other ranks' tokens, and slot 0's, write nothing."
    ),
    op_type="dsa_indexer",
    axes={
        "n_tokens": _KEY_AXES["n_tokens"],
        "n_heads": axis("Indexer heads.", 1, 128),
        "key_gate_cols": derived_axis(
            "The merged GEMM's columns: the key, then a gate per head.", f"{HEAD_DIM} + n_heads"
        ),
        "n_pages": _KEY_AXES["n_pages"],
    },
    attrs={
        "cp_world_size": attr(
            "Ranks of the decode context parallel group the index-K cache is sharded over by token.",
            8,
            1,
            2,
            4,
            param_name="cp_world_size",
            abbrev="cp",
        ),
    },
    # the tokens' widened slots are distinct: as many as the group's pages hold
    constraints=(f"n_tokens <= cp_world_size * {PAGE_SIZE} * n_pages",),
    inputs={
        "key_gate": TensorSpec(
            description="Each token's merged [wk | weights_proj] GEMM output: its key, then its head gates.",
            shape=("n_tokens", "key_gate_cols"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "query": TensorSpec(
            description="Each token's query heads, wq_b's output.",
            shape=("n_tokens", "n_heads", HEAD_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        # Kimi-K3.1's index_k_norm_fp32: sglang's LayerNorm holds float32 parameters, its norm float32 math
        "k_norm_weight": TensorSpec(
            description="k_norm's (LayerNorm) weight, float32.",
            shape=(HEAD_DIM,),
            dtype=_FP32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "k_norm_bias": TensorSpec(
            description="k_norm's bias, float32.",
            shape=(HEAD_DIM,),
            dtype=_FP32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "out_cache_loc": TensorSpec(
            description=(
                "Each token's widened slot: rank s % cp_world_size's, its local slot s // cp_world_size (page "
                f"local // {PAGE_SIZE}, key local % {PAGE_SIZE}); distinct but for sglang's graph padding rows, "
                "which all carry slot 0, a slot no sequence reads and no rank writes."
            ),
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(
                lo=0, hi=f"cp_world_size * {PAGE_SIZE} * n_pages - 1", distinct=True
            ),
        ),
        "index_k_cache": _KEY_INPUTS["index_k_cache"],
        "rank": ScalarSpec(
            description="This rank in the decode context parallel group.",
            dtype=DType.INT32,
            interval=(0, 7),
            default=0,
        ),
        "k_norm_eps": _KEY_INPUTS["k_norm_eps"],
    },
    outputs={
        "q_fp8": TensorSpec(
            description="Each token's query heads in fp8 at their scales.",
            shape=("n_tokens", "n_heads", HEAD_DIM),
            dtype=_FP8,
            error_bounds=_NOPE_BOUND,
        ),
        "head_weights": TensorSpec(
            description="Each token's head weights, each with its head's fp8 scale folded in.",
            shape=("n_tokens", "n_heads"),
            dtype=_FP32,
            error_bounds=_NOPE_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=DsaIndexerNopeTailReference(),
    baseline=DsaIndexerNopeTailBaseline(),
)

# The K-pool indexer's key and gate score are bf16 values of float32 sums: another summation order
# rounds a few of them to the next bf16 (2^-7 of a value at most), and a key's LayerNorm passes
# such a step of its input on. sglang's own key at 96 rows and fewer is further off (its wk
# projection there: up to 0.047 from the float32 sum's key at GLM-5.3-Flash's widths, MI355X),
# so the key's bound takes that; at more rows it is within two bf16 steps, as a kernel is.
_KPOOL_KEY_BOUND = ToleranceBound(absolute_tolerance=0.0625, relative_tolerance=2**-5)
_KPOOL_SCORE_BOUND = ToleranceBound(absolute_tolerance=2**-7, relative_tolerance=2**-6)

DSA_KPOOL_INDEXER_PREPARE = OpContract(
    contract_id="dsa_kpool_indexer_prepare@1.0",
    description=(
        "sglang's K-pool DSA indexer before its tail write and its scores on one rank "
        "(IndexerKPool._forward_cuda_target_verify on HIP, a model without RoPE in the indexer). "
        "Each query head is a head of q_lora wq_b^T, rounded to bf16, then the Hadamard transform "
        f"over its {HEAD_DIM} values (Sylvester order) times {HEAD_DIM}^-0.5, rounded to bf16, and "
        "quantized to q_fp8 at a scale of "
        f"2^ceil(log2(max(amax, {SCALE_FLOOR}) / {FP8_MAX:g})) of its values; its head weight is "
        f"(x weights_proj^T) * n_heads^-0.5 times that scale times {HEAD_DIM}^-0.5, in float32. "
        "Each token's key is LayerNorm(bf16(x wk^T)) (k_norm_weight, k_norm_bias, k_norm_eps) "
        "rounded to bf16, and its gate score x compress_gate^T rounded to bf16: what the tail "
        "write pools."
    ),
    op_type="dsa_indexer",
    axes={
        "n_tokens": _KEY_AXES["n_tokens"],
        "model_dim": _KEY_AXES["model_dim"],
        "q_lora_rank": axis("q_lora's width: wq_b's input.", 128, 16384),
        "n_heads": axis("Indexer heads.", 1, 128),
        "index_cols": derived_axis("wq_b's rows: the heads side by side.", f"n_heads * {HEAD_DIM}"),
    },
    inputs={
        "x": _KEY_INPUTS["x"],
        "q_lora": DSA_INDEXER_PREPARE.inputs["q_lora"],
        "wq_b": DSA_INDEXER_PREPARE.inputs["wq_b"],
        "wk": _KEY_INPUTS["wk"],
        "compress_gate": TensorSpec(
            description="index_kpool_compress_gate: the projection of a key's score in its pool.",
            shape=(HEAD_DIM, "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "weights_proj": TensorSpec(
            description=(
                "weights_proj: each head's weight, a row per head. The model holds it in float32 "
                "with its checkpoint's bf16 values: those values."
            ),
            shape=("n_heads", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "k_norm_weight": TensorSpec(
            description="k_norm's (LayerNorm) weight.",
            shape=(HEAD_DIM,),
            dtype=_FP32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "k_norm_bias": TensorSpec(
            description="k_norm's bias.",
            shape=(HEAD_DIM,),
            dtype=_FP32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "k_norm_eps": _KEY_INPUTS["k_norm_eps"],
    },
    outputs={
        "q_fp8": DSA_INDEXER_PREPARE.outputs["q_fp8"],
        "head_weights": DSA_INDEXER_PREPARE.outputs["head_weights"],
        "index_key": TensorSpec(
            description="Each token's key after k_norm.",
            shape=("n_tokens", HEAD_DIM),
            dtype=_BF16,
            error_bounds=_KPOOL_KEY_BOUND,
        ),
        "gate_score": TensorSpec(
            description="Each token's score per key value, the compress gate's.",
            shape=("n_tokens", HEAD_DIM),
            dtype=_BF16,
            error_bounds=_KPOOL_SCORE_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DsaKpoolIndexerPrepareReference(),
    baseline=DsaKpoolIndexerPrepareBaseline(),
)

CONTRACTS = (
    DSA_INDEXER_PREPARE,
    DSA_INDEXER_KEY_PREPARE,
    DSA_INDEXER_PREPARE_FP8,
    DSA_INDEXER_NOPE_TAIL,
    DSA_KPOOL_INDEXER_PREPARE,
)
