# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA layer on a speculative-only verify step, after its projections: the stretch of vLLM 0.35.0's
``KimiK3DeltaAttention._forward`` (``models/kimi_k3/amd/kda.py``) that AKLR runs as one op.

vLLM runs it as three launches when its AITER spec decode is off (the recurrent state's slots are apart by a
fractional row, which AITER's fused decode does not take): ``causal_conv1d_update`` over the step's windows,
``fused_recurrent_kda`` from each sequence's accepted state, and the output's ``FusedRMSNormGated``.

vLLM keeps a layer's two states in one pool: a slot's convolution state (its positions by channel), then its
recurrent states, the next slot a block row on. Its two views of that pool share their bytes' range, which no written
tensor of an AKLR op may share with another, so the op takes the pool's rows as they lie, in one tensor, as
``kimi_k3_kda_pre`` takes them (``strided_rows``)."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    StridedRows,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import HEAD_DIM
from aklr.plugins.vllm.models.kimi_k3.kda_spec_fused.baseline import KimiK3KdaSpecFusedBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_spec_fused.reference import KimiK3KdaSpecFusedReference

__all__ = ["CONTRACTS", "KIMI_K3_KDA_SPEC_FUSED"]


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_KDA_SPEC_FUSED = OpContract(
    contract_id="kimi_k3_kda_spec_fused@1.0",
    description="Kimi-K3's KDA layer on a speculative-only verify step, after its projections: the causal convolution of the packed q|k|v rows against each sequence's convolution state, the gated delta rule from the state of each sequence's accepted token, and the output's gated RMSNorm.",
    op_type="kda_spec_fused",
    axes={
        "n_seqs": axis("Sequences of the step.", 1, 1024, is_var=True),
        "n_tokens": axis("Tokens of every window, back to back.", 1, 16384, is_var=True),
        # the kernel reaches its slots through state_indices: any cache size serves
        "n_slots": axis("Slots of the state pool.", 2, 65536, is_var=True, any_size=True),
        "n_heads": axis("KDA heads on this rank.", 1, 128),
        "head_dim": axis("Width of a head.", HEAD_DIM, HEAD_DIM),
        "slot_rows": axis(
            "A slot's rows of 128 bf16 words: its convolution state's (a position is 3 * n_heads of them), then its "
            "recurrent states' (a row of 128 float32 is two).",
            268,
            39680,
        ),
        "conv_rows": derived_axis(
            "Convolution state positions a slot holds: the width's 3 taps of history and one a draft.",
            f"(slot_rows // n_heads - {2 * HEAD_DIM}) // 3",
        ),
        "conv_dim": derived_axis("Channels of a packed q|k|v row.", "3 * n_heads * head_dim"),
    },
    inputs={
        "mixed_qkv": TensorSpec(
            description=(
                "Each token's packed q|k|v row before the convolution, the rows an even number of words apart (vLLM "
                "pads its fused projection's row to a multiple of 16)."
            ),
            shape=("n_tokens", "conv_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "conv_weight": TensorSpec(
            description="The convolution's taps, a channel's four in a row (vLLM holds them in float32).",
            shape=("conv_dim", 4),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "states": TensorSpec(
            description=(
                "vLLM's state pool as this layer's slots lie in it, in rows of 128 bf16 words: slot s's convolution "
                "state, its positions by channel (conv_rows rows of conv_dim), then its recurrent states, each "
                "head's (v, k) state (n_heads * 128 rows of 128 float32, each two of the words, the low one first). "
                "A window's history is the 3 positions from seed = num_accepted_tokens - 1 of its first token's "
                "slot; token t writes its row at position 2 + t, and after the window positions 0 and 1 take the "
                "history's last two. Each state is bounded in its own type: the convolution state's rows are copied, "
                "never computed, and held word for word; the recurrent states by the bound, a window's float32 steps "
                "each written out, from a convolution in float32, and the slots no token writes word for word. The "
                "slots are an even number of words apart from an even word, as vLLM's pool holds them (its recurrent "
                "states are float32)."
            ),
            shape=("n_slots", "slot_rows", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            mutable=True,
            error_bounds=ToleranceBound(absolute_tolerance=2e-3, relative_tolerance=2e-3),
        ),
        "raw_g": TensorSpec(
            description="The full-rank gate projection, before g_bias and the activation.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # drawn small, as kimi_k3_kda_decode_spec's: g_bias and a_log set each channel's decay
            distribution=LecunNormalDistribution(fan_in="head_dim"),
        ),
        "raw_beta": TensorSpec(
            description="The beta projection, before the sigmoid.",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "a_log": TensorSpec(
            description="Log of each head's gate scale (vLLM's A_log).",
            shape=("n_heads",),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=LogUniformDistribution(log2_lo="-2", log2_hi="1.47"),
            lifetime="weight",
        ),
        "g_bias": TensorSpec(
            description="The gate's per-channel bias (vLLM's dt_bias).",
            shape=("n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "out_gate": TensorSpec(
            description=(
                "The output gate projection, before the sigmoid, its rows an even number of words apart (as "
                "mixed_qkv's)."
            ),
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "norm_weight": TensorSpec(
            description="The output RMSNorm's weight (vLLM's o_norm.weight, the model's dtype).",
            shape=("head_dim",),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "state_indices": TensorSpec(
            description=(
                "Each token's slot, window by window (vLLM's [n_seqs, window] rows), every one positive and distinct: "
                "no padded window (a FULL graph's sequences past the step's, vLLM's NULL_BLOCK_ID 0, where its "
                "capture sizes skip a multiple of the window)."
            ),
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=1, hi="n_slots - 1", distinct=True),
        ),
        "num_accepted_tokens": TensorSpec(
            description="Each sequence's tokens accepted at its last step, 1 .. its window.",
            shape=("n_seqs",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=1, hi="n_tokens // n_seqs"),
        ),
        "lower_bound": ScalarSpec(
            description="The gate's floor per token (Kimi-K3's gate_lower_bound); vLLM asserts it in [-5, 0).",
            dtype=DType.FLOAT32,
            interval=(-5.0, -(2.0**-126)),
            default=-5.0,
        ),
        "norm_eps": ScalarSpec(
            description="The output RMSNorm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=1e-5,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The normed, gated KDA output of every token.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # a float32 result rounded to bf16, its rtol widened by one more bf16 rounding (2**-7)
            error_bounds=ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-2 + 2**-7),
        ),
    },
    constraints=(
        "n_tokens % n_seqs == 0",
        "n_tokens < n_slots",
        # a slot is a convolution state and every head's recurrent states
        f"slot_rows == n_heads * (3 * conv_rows + {2 * HEAD_DIM})",
        # a window's tokens land at positions 2 .. 2 + window - 1 of its slot
        "n_tokens // n_seqs + 2 <= conv_rows",
    ),
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: q|k|v, beta and the output gate columns of its fused projection; a slot's two states a dense
            # run of its block row, the next slot a block row on
            "strided_rows": LayoutVariant(
                layouts={
                    "mixed_qkv": StridedRows(),
                    "raw_beta": StridedRows(),
                    "out_gate": StridedRows(),
                    "states": StridedRows(),
                },
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    reference=KimiK3KdaSpecFusedReference(),
    baseline=KimiK3KdaSpecFusedBaseline(),
)

CONTRACTS = (KIMI_K3_KDA_SPEC_FUSED,)
