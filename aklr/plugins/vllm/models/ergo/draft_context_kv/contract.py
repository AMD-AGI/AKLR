# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft (a Qwen3 decoder of five layers): the context rows' K and V of every layer, written into
each layer's paged KV cache, as one call.

Each draft step stores the target's hidden states of the step (7 a request at decode: c1 7, c2 14, c8 56) as the
draft's context: ``DFlashQwen3Model.precompute_and_store_context_kv`` RMS-norms them (``hidden_norm``), projects
them through the K / V rows of every layer's ``qkv_proj`` stacked into one weight (five layers of one KV head of
128: 1280 columns), then per layer RMS-norms K (``k_norm``), applies NeoX RoPE at the rows' positions and writes K
and V into the layer's cache at the rows' slots. vLLM runs it as three launches on Ergo's AMD path: its
``rms_norm``, the GEMM (hipBLASLt) and amd_kernels' ``kv_norm_rope_insert_multilayer``. The draft's query rows
attend to these entries afterwards (amd_kernels' ``swa_draft_block``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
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
)
from aklr.plugins.vllm.models.ergo.draft_context_kv.baseline import ErgoDraftContextKvBaseline
from aklr.plugins.vllm.models.ergo.draft_context_kv.reference import LAYERS, ErgoDraftContextKvReference

__all__ = ["CACHES", "CONTRACTS", "ERGO_DRAFT_CONTEXT_KV"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
# the projection, the norms and RoPE rounded to bf16 or kept in float32 (2**-9 each), RoPE's two products adding
# up to |cos| + |sin| of them, then the entry's own rounding: under 2e-2 + 2**-6 |y| on the contract's draws (the
# draft front's bound, on the same projection, norms and RoPE)
_ROWS_BOUND = ToleranceBound(absolute_tolerance=2e-2, relative_tolerance=2**-6)
# the layers' caches, one input each: the draft's five layers' caches are tensors of their own
CACHES = tuple(f"kv_cache{layer}" for layer in range(LAYERS))


def _tensor(
    description, shape, dtype=_BF16, distribution=_FINITE, *, weight=False, mutable=False, bound=None
):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        mutable=mutable,
        error_bounds=bound if bound is not None else (),
    )


ERGO_DRAFT_CONTEXT_KV = OpContract(
    contract_id="ergo_draft_context_kv@1.0",
    description=(
        "Per row: x = bf16(s * rsqrt(mean(s**2) + eps) * norm_weight) in float32, s the row of states; kv = "
        "x @ kv_weight^T summed in float32: layer l's K its columns l * 2 * head_dim onwards, its V the next "
        "head_dim (one KV head a layer). For each layer l: k = K * rsqrt(mean(K**2) + eps) * k_norm_weight[l], "
        "then NeoX RoPE at the row's position (cos, sin = cos_sin_cache[position] halves; k1, k2 = k halves; "
        "out = (k1 cos - k2 sin, k2 cos + k1 sin)); where slot_mapping[row] >= 0, kv_cache<l>[slot // "
        "block_size, 0, slot % block_size] = (bf16 k, bf16 V), every other entry of the caches as it was. "
        "kv = bf16 of the projection. The projection, the norms and RoPE may be kept in float32 or rounded to "
        "bf16 (vLLM rounds the projection and the K norm)."
    ),
    op_type="draft_context_kv",
    axes={
        "n_rows": axis(
            "Rows in this call: the step's context rows (7 a request at decode).", 1, 4096, is_var=True
        ),
        "hidden": axis("Hidden size.", 256, 16384, multiple_of=256),
        "layers": axis("Draft layers, one cache input each.", LAYERS, LAYERS),
        "kv_heads": axis("KV heads a layer on this rank (one: the kernels are written for it).", 1, 1),
        "head_dim": axis("A head's channels.", 64, 256, multiple_of=64),
        "kv_cols": axis("kv_weight's rows: layers * 2 * kv_heads * head_dim.", 128, 16384, multiple_of=64),
        "kv_width": axis("A cache entry's channels: K's head_dim, then V's.", 128, 512, multiple_of=128),
        # the kernel reaches the caches and the RoPE table through the rows' slots and positions
        "n_blocks": axis("Blocks of each layer's KV cache.", 1, 1 << 22, is_var=True, any_size=True),
        "block_size": axis("Tokens a cache block.", 16, 1024, multiple_of=16),
        "max_pos": axis("Rows of the RoPE table.", 1, 1 << 22, is_var=True, any_size=True),
    },
    constraints=(
        "kv_cols == layers * 2 * kv_heads * head_dim",
        "kv_width == 2 * head_dim",
        # drawn slots are distinct, -1 at most once
        "n_rows <= n_blocks * block_size",
    ),
    inputs={
        "states": _tensor(
            "The context rows: the target's hidden states the draft stores.", ("n_rows", "hidden")
        ),
        "norm_weight": _tensor("hidden_norm's weight.", ("hidden",), distribution=_NORM_WEIGHT, weight=True),
        "kv_weight": _tensor(
            "The K / V rows of every layer's qkv_proj on this rank, stacked by layer (K then V), row-major.",
            ("kv_cols", "hidden"),
            distribution=LecunNormalDistribution(fan_in="hidden"),
            weight=True,
        ),
        "k_norm_weight": _tensor(
            "Every layer's k_norm weight, a row a layer.",
            ("layers", "head_dim"),
            distribution=_NORM_WEIGHT,
            weight=True,
        ),
        # cosines and sines lie in [-1, 1]: drawn in [2**-8, 1] (the draft front's)
        "cos_sin_cache": _tensor(
            "rotary_emb's table: a position's head_dim / 2 cosines, then its sines.",
            ("max_pos", "head_dim"),
            distribution=LogUniformDistribution(log2_lo="-8", log2_hi="0"),
            weight=True,
        ),
        "positions": _tensor(
            "Each row's position.", ("n_rows",), _I64, IntRangeDistribution(lo=0, hi="max_pos - 1")
        ),
        "slot_mapping": _tensor(
            "Each row's cache slot (every layer's), block * block_size + offset; -1 writes nothing.",
            ("n_rows",),
            _I64,
            IntRangeDistribution(lo=-1, hi="n_blocks * block_size - 1", distinct=True),
        ),
        **{
            name: _tensor(
                f"Layer {layer}'s KV cache: each block's KV head, its block_size entries of K then V.",
                ("n_blocks", "kv_heads", "block_size", "kv_width"),
                mutable=True,
                bound=_ROWS_BOUND,
            )
            for layer, name in enumerate(CACHES)
        },
        "eps": ScalarSpec(
            description="Added to every mean square (Ergo's DSpark draft: 1e-12).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1e-5),
            default=1e-12,
        ),
    },
    outputs={
        "kv": TensorSpec(
            description="The projection's rows, bf16: vLLM's all_kv, which the caches' entries are made from.",
            shape=("n_rows", "kv_cols"),
            dtype=_BF16,
            error_bounds=_ROWS_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # bounded: the norms' and the GEMM's float32 sums are in the kernel's order
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=ErgoDraftContextKvReference(),
    baseline=ErgoDraftContextKvBaseline(),
)

CONTRACTS = (ERGO_DRAFT_CONTEXT_KV,)
