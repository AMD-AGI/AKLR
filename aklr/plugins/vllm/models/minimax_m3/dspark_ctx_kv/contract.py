# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3.1's DSpark draft on vLLM 0.35 stores its context tokens' K and V into every draft layer's cache
(``MiniMaxM3DSparkModel.precompute_and_store_context_kv``, ``models/minimax_m3/common/dspark.py``). From the fused
K/V projection's output on, ROCm runs it as fourteen launches (``DFlashQwen3Model.precompute_and_store_context_kv``,
``model_executor/models/qwen3_dflash.py``): the permute copy, a Gemma K-norm a layer and their stack, positions
repeated a layer, NeoX RoPE, a cache write a layer. vLLM's one-launch writer (``DSparkContextKVWriter``) runs on CUDA
only. The op is that stretch; the hidden norm and the projection before it stay vLLM's."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    SqnrBound,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.dspark_ctx_kv.baseline import MinimaxM3DsparkCtxKvBaseline
from aklr.plugins.vllm.models.minimax_m3.dspark_ctx_kv.reference import MinimaxM3DsparkCtxKvReference

__all__ = ["CACHES", "CONTRACTS", "MINIMAX_M3_DSPARK_CTX_KV"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
# A draft layer's cache an input: vLLM gives each layer its own view, and with its extensible KV cache (on by default
# in 0.35) its own storage, a granule-padded segment apart from the next, so no one tensor spans them
CACHES = tuple(f"kv_cache_{layer}" for layer in range(5))

# The cache is fp8 of bf16 math. A kernel rounding RoPE's products and sum to bf16 (vLLM's rotary kernel computes
# in c10::BFloat16) is up to 2**-9 of |x cos| + |y sin| off the float32 reference, a pair that cancels leaving that
# whole; the K-norm's sum in another order rounds a value to the next bf16. Either can put a value one fp8 step
# (2**-3 of it) from the reference's: one step and 2**-3 (normed K values reach about 8, so a cancelling pair's
# products about 2**-6 each).
_CACHE_BOUND = ToleranceBound(absolute_tolerance=2**-3, relative_tolerance=2**-3)
# The cache's bytes before the call: 64 to 256, far from any stored K or V (normed K is about 1 and at most some 16,
# V is the projection's), so that a value not stored, or one stored at another slot, layer or head, fails the bound
_UNWRITTEN = LogUniformDistribution(log2_lo=6, log2_hi=8)
# cos and sin of the rotary angles: drawn in (0, 1], the magnitudes of a real table
_ROTARY = LogUniformDistribution(log2_lo=-8, log2_hi=0)
# no_values has no element to compare
_EMPTY_BOUND = SqnrBound(min_sqnr_db=0.0)

MINIMAX_M3_DSPARK_CTX_KV = OpContract(
    contract_id="minimax_m3_dspark_ctx_kv@1.0",
    description=(
        "MiniMax-M3.1's DSpark context K/V write on one rank. For token t whose slot s = slot_mapping[t] is not -1, "
        "layer l and head h: k = all_kv[t, l, 0, h] normed as Gemma's RMSNorm, kn = bf16(k * rsqrt(mean(k**2) + "
        "eps) * (1 + k_norm_weight[l])) in float32; kn's first rotary_dim values turned by NeoX RoPE at positions[t]: "
        "for i < r = rotary_dim // 2, with c = cos_sin_cache[positions[t], i] and z = cos_sin_cache[positions[t], "
        "r + i], kn[i] becomes kn[i] c - kn[r + i] z and kn[r + i] becomes kn[r + i] c + kn[i] z; then layer l's "
        "cache kv_cache_<l>[s // block_size, h, s % block_size] holds the turned K's head_dim values and then those "
        "of v = all_kv[t, l, 1, h], each in fp8 e4m3 of its value, unscaled. A token whose slot is -1 is padding and "
        "writes nothing; no other byte of any cache changes. no_values has no element."
    ),
    op_type="dspark_ctx_kv",
    axes={
        # any count serving makes (a CUDA graph's width, a prefill's tokens): the kernel guards its rows, and its
        # build depends on no count
        "n_tokens": axis(
            "Context tokens in this call, a CUDA graph's padding rows included.",
            1,
            65536,
            is_var=True,
            any_size=True,
        ),
        "n_layers": axis("Draft layers (MiniMax-M3.1-Flash's 5), a cache input each.", 5, 5),
        "n_kv_heads": axis("KV heads on this rank (one at TP4).", 1, 16),
        "head_dim": axis("A head's values.", 128, 128),
        "rotary_dim": axis("A head's leading values RoPE turns (partial RoPE: 64).", 16, 128, multiple_of=16),
        "n_positions": axis("Rows of the rotary table.", 1, 1 << 24, is_var=True, any_size=True),
        "n_blocks": axis("Pages of each layer's cache.", 1, 1 << 24, is_var=True, any_size=True),
        "block_size": axis("Tokens a page.", 16, 1024, multiple_of=16),
        "cache_width": derived_axis("A cached token's head: K's values, then V's.", "2 * head_dim"),
    },
    constraints=(
        "rotary_dim <= head_dim",
        # distinct slots, -1 among them
        "n_tokens <= n_blocks * block_size + 1",
    ),
    inputs={
        "all_kv": TensorSpec(
            description=(
                "The fused K/V projection's output, token-major: each context token's K and V of every layer "
                "(vLLM's _project_context_kv_token_major)."
            ),
            shape=("n_tokens", "n_layers", 2, "n_kv_heads", "head_dim"),
            dtype=_BF16,
            # a projection's scale, so that the norm's rsqrt is far from 1
            distribution=LecunNormalDistribution(fan_in="head_dim"),
        ),
        "k_norm_weight": TensorSpec(
            description="Each layer's K-norm weight, stacked (Gemma's: 1 + weight scales the values).",
            shape=("n_layers", "head_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "cos_sin_cache": TensorSpec(
            description="The rotary table: a row a position, its rotary_dim // 2 cosines, then its sines.",
            shape=("n_positions", "rotary_dim"),
            dtype=_BF16,
            distribution=_ROTARY,
            lifetime="weight",
        ),
        "positions": TensorSpec(
            description="Each token's position: its row of the rotary table.",
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
        ),
        "slot_mapping": TensorSpec(
            description="Each token's distinct cache slot (page slot // block_size, token slot % block_size), or -1 "
            "for a padding row.",
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=-1, hi="n_blocks * block_size - 1", distinct=True),
        ),
        **{
            name: TensorSpec(
                description=(
                    f"Draft layer {layer}'s cache (vLLM's view of it, in its layer-outermost layout): pages of "
                    "block_size tokens a KV head, a token's K values then its V values. The context tokens' K and V "
                    "are stored into it."
                ),
                shape=("n_blocks", "n_kv_heads", "block_size", "cache_width"),
                dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
                distribution=_UNWRITTEN,
                mutable=True,
                error_bounds=_CACHE_BOUND,
            )
            for layer, name in enumerate(CACHES)
        },
        "eps": ScalarSpec(
            description="The K-norm's epsilon.", dtype=DType.FLOAT32, interval=(1e-12, 1e-3), default=1e-6
        ),
    },
    outputs={
        "no_values": TensorSpec(
            description="No values: the op's results are the caches, and a contract declares an output.",
            shape=(0,),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=_EMPTY_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MinimaxM3DsparkCtxKvReference(),
    baseline=MinimaxM3DsparkCtxKvBaseline(),
)

CONTRACTS = (MINIMAX_M3_DSPARK_CTX_KV,)
