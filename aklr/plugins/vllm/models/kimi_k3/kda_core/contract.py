# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 KDA layer on one rank from its in-projection's rows to its attention's output (o_proj's input), in a
speculative verify step, as vLLM 0.34.0 runs it on ROCm with aiter (``KimiK3DeltaAttention`` in
``models/kimi_k3/amd/kda.py``): f_b_proj on the f_a columns, then aiter's fused convolution, gated delta rule and gated
output norm (``rocm_aiter_ops.kda_fused_recurrent_spec_decode``). vLLM runs it as two or three launches: f_b's GEMM
(after a copy of the strided f_a columns from about 64 rows) and aiter's kernel.

The in-projection's output is one row a token (q, k, v, the output gate, f_a, b, padding), handed over whole. The two
states are one pool in vLLM (a slot's convolution inputs, then its recurrent states), taken as its rows in one tensor
as ``kimi_k3_kda_pre`` takes them: no written tensor of an op may share a byte with another."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    SqnrBound,
    StridedRows,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.kda_core.baseline import KimiK3KdaCoreBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_core.reference import HEAD_DIM, KimiK3KdaCoreReference

__all__ = ["CONTRACTS", "KIMI_K3_KDA_CORE", "MAX_VERIFY"]

# tokens a request verifies: DSpark's 5 (4 drafts), up to 8
MAX_VERIFY = 8

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
# the states' float32 steps in another order than the reference's: vLLM's own test of its fused launch holds both
# states to a relative error of 1e-3 (60 dB)
_STATE = SqnrBound(min_sqnr_db=60.0)


def _tensor(description, shape, dtype, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_KDA_CORE = OpContract(
    contract_id="kimi_k3_kda_core@1.0",
    description=(
        "A Kimi-K3 KDA layer on one rank of the TP group from its in-projection's rows to its attention's output, in "
        "a speculative verify step, as vLLM's KimiK3DeltaAttention runs it between in_proj_qkvgfab and o_proj. projected: "
        "a token's in-projection row, every query head's channels, every key head's, every value head's, every "
        "head's output gate, the gate's 128 inputs f_a, then each head's beta input b (its last columns padding); "
        "a = f_a fb_weight^T rounded to bf16, a head's 128 key channels after another. states[s] holds slot s in "
        "rows of 128 bf16 words: first conv[s], its convolution inputs (state_len rows of conv_dim), then rec[s], its "
        "recurrent states (n_heads * 128 rows of 128 float32, each two of the words, the low one first). Request r "
        "verifies tokens r * T to r * T + T - 1 (T = n_verify) with slots state_indices[r * T ..], n = "
        "num_accepted_tokens[r]. Its start slot is its token n - 1's; where that is <= 0 (vLLM's padding) the "
        "request's core rows are zero and nothing is written. Else its convolution input is rows n - 1, n and n + 1 "
        "of conv at its first token's slot, then its tokens' query, key and value channels: token t's channel c is "
        "SiLU of the sum of the four inputs ending at it times conv_weight[c], oldest first, in float32; where the "
        "first slot is positive its conv becomes rows n and n + 1, then the tokens' channels. Head h: q is "
        "L2-normalized (x * rsqrt(sum(x**2) + 1e-6)) and multiplied by 128 ** -0.5, k is L2-normalized; g = "
        "lower_bound * sigmoid(exp(a_log[h]) * (a + dt_bias[h])), beta = sigmoid(b). From the state S[v, k] = "
        "rec[start, h * 128 + v, k], token by token S = S * exp(g) along k, S = S + beta * (v - S k) outer k, o = S "
        "q, and S is written to the token's slot where that is positive. core = o * rsqrt(mean(o**2) + eps) * "
        "onorm_weight * sigmoid(the head's output gate), the mean over a head's 128, rounded to bf16. Slots no "
        "token writes and all other inputs are preserved."
    ),
    op_type="kda_core",
    axes={
        "n_seqs": axis("Requests verified, vLLM's graph padding requests included.", 1, 1024, is_var=True),
        "slot_rows": axis(
            "A slot's rows of 128 bf16 words: its convolution inputs' (a state row is 3 * n_heads of them), then "
            "its recurrent states' (a row of 128 float32 is two).",
            268,
            39680,
        ),
        "state_len": derived_axis(
            "Rows of a slot's convolution state: the two inputs before a step's tokens, then the tokens'.",
            f"(slot_rows // n_heads - {2 * HEAD_DIM}) // 3",
        ),
        "n_verify": derived_axis(
            "Tokens a request verifies: the one after its accepted token, then its drafts.", "state_len - 2"
        ),
        "n_tokens": axis("Tokens verified, request by request.", 1, 8192, is_var=True),
        "n_heads": axis("KDA heads on this rank, query, key and value alike.", 1, 128),
        # the kernel reaches its slots through state_indices: any cache size serves
        "n_slots": axis("Slots of the state pool.", 2, 65536, is_var=True, any_size=True),
        "proj": derived_axis("A projection's width: every head's 128.", f"n_heads * {HEAD_DIM}"),
        "conv_dim": derived_axis(
            "Convolution channels: every query head's, then every key head's, then every value head's.",
            f"3 * n_heads * {HEAD_DIM}",
        ),
        "in_rows": derived_axis(
            "Columns of an in-projection row: the convolution's channels, every head's output gate, f_a's 128, a b "
            "per head, padded to a multiple of 16.",
            f"ceil_div(4 * n_heads * {HEAD_DIM} + {HEAD_DIM} + n_heads, 16) * 16",
        ),
    },
    constraints=(
        # a slot is a convolution state of 3 to 10 rows and every head's recurrent states
        f"slot_rows == n_heads * (3 * state_len + {2 * HEAD_DIM})",
        "state_len >= 3",
        f"state_len <= {MAX_VERIFY + 2}",
        "n_tokens == n_seqs * n_verify",
        # drawn slots are distinct and positive
        "n_tokens < n_slots",
    ),
    inputs={
        "projected": _tensor(
            "The in-projection's output, a row a token: q, k, v, the output gate, f_a, b, padding columns.",
            ("n_tokens", "in_rows"),
            _BF16,
        ),
        "fb_weight": _tensor(
            "f_b_proj's weight on this rank.",
            ("proj", HEAD_DIM),
            _BF16,
            LecunNormalDistribution(fan_in=HEAD_DIM),
            weight=True,
        ),
        "conv_weight": _tensor(
            "Each channel's four causal taps, the oldest input's first.", ("conv_dim", 4), _FP32, weight=True
        ),
        "states": _tensor(
            "vLLM's state pool as this layer's slots lie in it: slot by slot, a slot's convolution inputs, oldest "
            "first (the two before its last step's tokens, then theirs), then its recurrent states, each head's "
            "(v, k) state, the head's 128 rows of 128 keys in float32.",
            ("n_slots", "slot_rows", HEAD_DIM),
            _BF16,
            mutable=True,
            error_bounds=_STATE,
        ),
        "a_log": _tensor(
            "Log of each head's gate scale (vLLM's A_log).",
            ("n_heads",),
            _FP32,
            # log(U[1, 16]), as KDA initializes it: exp(a_log) in [1.3, 16]
            LogUniformDistribution(log2_lo=-2, log2_hi=1.47),
            weight=True,
        ),
        "dt_bias": _tensor(
            "The gate's bias, one per key channel (vLLM's dt_bias, flat).",
            ("n_heads", HEAD_DIM),
            _FP32,
            weight=True,
        ),
        "onorm_weight": _tensor("o_norm's weight.", (HEAD_DIM,), _BF16, _NORM_WEIGHT, weight=True),
        "state_indices": _tensor(
            "Each token's slot, request by request (vLLM's [n_seqs, n_verify] rows of its block table); the "
            "positive ones distinct.",
            ("n_tokens",),
            _INT32,
            # drawn positive, so that every timed token steps a state: the zero rows of a start slot <= 0 are the
            # reference's
            IntRangeDistribution(lo=1, hi="n_slots - 1", distinct=True),
        ),
        "num_accepted_tokens": _tensor(
            "Each request's tokens accepted at its last step, 1 .. n_verify.",
            ("n_seqs",),
            _INT32,
            IntRangeDistribution(lo=1, hi="n_verify"),
        ),
        "eps": ScalarSpec(
            description="Added to the mean square of a head's output in the gated norm (vLLM's o_norm.eps).",
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
        "lower_bound": ScalarSpec(
            description="The gate's floor (Kimi-K3's gate_lower_bound); vLLM asserts it in [-5, 0).",
            dtype=DType.FLOAT32,
            interval=(-5.0, -(2.0**-126)),
            default=-5.0,
        ),
    },
    outputs={
        "core": TensorSpec(
            description="Each token's attention output on this rank, zero for a padding request's tokens.",
            shape=("n_tokens", "proj"),
            dtype=DTypeSpec(same_as_tensor="projected"),
            # a rounding of a = f_a fb_weight^T to bf16 that flips with the summation order moves a decay by up to
            # 2**-8 of it: vLLM's own test of its fused launch asks a cosine of 0.9999 (37 dB)
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: a slot's two states a dense run of its block row, the next slot a block row on
            "strided_rows": LayoutVariant(
                layouts={"states": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3KdaCoreReference(),
    baseline=KimiK3KdaCoreBaseline(),
)

CONTRACTS = (KIMI_K3_KDA_CORE,)
