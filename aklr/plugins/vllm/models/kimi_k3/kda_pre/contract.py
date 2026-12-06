# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 KDA layer from the stream entering it to its attention's output on one rank (o_proj's input), in a
speculative verify step, as vLLM runs it on ROCm (``KimiDecoderLayer.forward_attn_residual`` up to o_proj and
``KimiK3DeltaAttention``, ``models/kimi_k3/amd``): the attention side's attention-residual read, the in-projection,
the causal convolution on each request's window, the gated delta rule from the state of each request's accepted
token and the gated output norm. One rank's own: the heads are split over the TP group.

vLLM keeps a layer's convolution state and recurrent states in one pool: a slot's recurrent states right after its
convolution state, the next slot a block row on. Its two views of that pool share their bytes' range, which no
written tensor of an AKLR op may share with another, so the op takes the pool's rows as they lie, in one tensor: a
slot's rows of bf16 words, the slots apart by more than their rows (``strided_rows``), in which it reads and writes
both states. The reference, the baseline and the kernel take the two as typed views of it.

A layer's place in the bank is a scenario (the rows written before it, whether it starts a block): a launch is
built for it, and Kimi-K3.1's 68 KDA layers after the first are 15 of them.

``kimi_k3_kda_pre_fp8`` is the layer as Kimi-K3's daily recipe has vLLM run it: the in-projection quantized online
by vLLM's ``fp8_per_channel`` (``--quantization-config '{"targets": {"*in_proj_qkvgfab": "fp8_per_channel"}}'``),
its weight float8_e4m3fn with a float32 scale an output row, held for aiter's preshuffled per-token GEMM in
``shuffle_weight``'s 16 x 16 tiles, and the mixed rows quantized per token by the attention residual in front of
it."""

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
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.kda_pre.baseline import KimiK3KdaPreBaseline, KimiK3KdaPreFp8Baseline
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import (
    HEAD_DIM,
    KimiK3KdaPreFp8Reference,
    KimiK3KdaPreReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_KDA_PRE", "KIMI_K3_KDA_PRE_FP8"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# Each state is bounded in its own type over the whole pool (the reference's check), of which a call writes its
# requests' slots and leaves the rest as they were: the check holds those word for word. A convolution input is a
# projection's output rounded to bf16, which a kernel that sums it in another order lands, next to a rounding
# midpoint, on the other neighbour: no per-element bound fits next to zero. vLLM's own test of the launch against its ops holds both states to a
# relative error of 1e-3 (60 dB) on caches of the call's slots alone.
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


def _bf16_linear(description, rows, cols):
    return _tensor(description, (rows, cols), _BF16, LecunNormalDistribution(fan_in=cols), weight=True)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_KDA_PRE = OpContract(
    contract_id="kimi_k3_kda_pre@1.0",
    description=(
        "A Kimi-K3 KDA layer from the stream entering it to its attention's output on one rank of the TP group, in "
        "a speculative verify step, as vLLM's KimiDecoderLayer runs it up to o_proj. p = prefix + delta rounded "
        "to bf16, stored back to prefix; with write_bank, bank[:, n_blocks] = p. x: the rows bank[:, :n_blocks] "
        "and p, each row r scoring (r . (res_proj_weight * res_norm_weight)) * rsqrt(mean(r**2) + eps), mixed by "
        "the softmax of the scores, the mix normalized by rsqrt(mean(mix**2) + eps) * in_norm_weight, rounded to "
        "bf16. The in-projection x in_weight^T, rounded to bf16: every query head's channels, every key head's, "
        "every value head's, every head's output gate, the gate's 128 inputs f_a, then each head's beta input b "
        "(its last rows are padding); a = f_a fb_weight^T rounded to bf16, a head's 128 key channels after another. "
        "states[s] holds slot s in rows of 128 bf16 words: first conv[s], its convolution inputs (state_len rows "
        "of conv_dim), then rec[s], its recurrent states (n_heads * 128 rows of 128 float32, each two of the "
        "words, the low one first). "
        "Request r verifies tokens r * T to r * T + T - 1 (T = n_verify) with slots state_indices[r * T ..], "
        "n = num_accepted_tokens[r]. Its convolution input is rows n - 1, n and n + 1 of conv at its first "
        "token's slot, then its tokens' query, key and value channels: token t's channel c is SiLU of the sum of "
        "the four inputs ending at it times conv_weight[c], oldest first, rounded to bf16; where that slot is "
        "positive its conv becomes rows n and n + 1, then the tokens' channels. Head h: q is L2-normalized "
        "(x * rsqrt(sum(x**2) + 1e-6)) and multiplied by 128 ** -0.5, k is L2-normalized; g = lower_bound * "
        "sigmoid(exp(a_log[h]) * (a + dt_bias[h])), beta = sigmoid(b). The request starts from the state S[v, k] "
        "= rec[slot, h * 128 + v, k] of the start slot, its token n - 1's; where that is positive, token "
        "by token S = S * exp(g) along k, S = S + beta * (v - S k) outer k, o = S q rounded to bf16, and S is "
        "written to the token's slot where that is positive; where the start slot is <= 0 (vLLM's padding) the "
        "request's o are zero and no state slot is written. core = o * rsqrt(mean(o**2) + eps) * onorm_weight * "
        "sigmoid(the head's output gate), the mean over a head's 128, rounded to bf16. Slots no token writes and "
        "all other inputs are preserved."
    ),
    op_type="kda_pre",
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
        "n_tokens": axis("Tokens verified, request by request.", 2, 16384, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "n_heads": axis("KDA heads on this rank, query, key and value alike.", 1, 128),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
        # the kernel reaches its slots through state_indices: any cache size serves
        "n_slots": axis("Slots of the state pool.", 2, 65536, is_var=True, any_size=True),
        "proj": derived_axis("A projection's width: every head's 128.", f"n_heads * {HEAD_DIM}"),
        "conv_dim": derived_axis(
            "Convolution channels: every query head's, then every key head's, then every value head's.",
            f"3 * n_heads * {HEAD_DIM}",
        ),
        "in_rows": derived_axis(
            "in_weight's rows: the convolution's channels, every head's output gate, f_a's 128, a b per head, "
            "padded to a multiple of 16.",
            f"ceil_div(4 * n_heads * {HEAD_DIM} + {HEAD_DIM} + n_heads, 16) * 16",
        ),
    },
    attrs={
        "n_blocks": attr(
            "Bank rows written so far, all of which the mix reads.",
            8,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            default=8,
            param_name="n_blocks",
            abbrev="blocks",
        ),
        "write_bank": attr(
            "Whether p also becomes bank row n_blocks: the layer starts a block.",
            False,
            True,
            default=False,
            param_name="write_bank",
            abbrev="write",
        ),
    },
    constraints=(
        # a slot is a convolution state of 4 to 18 rows and every head's recurrent states
        f"slot_rows == n_heads * (3 * state_len + {2 * HEAD_DIM})",
        "state_len >= 4",
        "state_len <= 18",
        "n_blocks <= n_bank_rows",
        "(not write_bank) or n_blocks < n_bank_rows",
        "n_tokens == n_seqs * n_verify",
        # drawn slots are distinct and positive
        "n_tokens < n_slots",
    ),
    inputs={
        "prefix": _tensor(
            "The stream entering the layer: this block's layer outputs so far; p is stored back to it.",
            ("n_tokens", "model_dim"),
            _BF16,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "delta": _tensor(
            "The layer before's output, not yet in the prefix.", ("n_tokens", "model_dim"), _BF16
        ),
        "bank": _tensor(
            "Each token's bank: the embedding, then the sum of each block of layers' outputs.",
            ("n_tokens", "n_bank_rows", "model_dim"),
            _BF16,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "res_proj_weight": _tensor(
            "self_attention_res_proj's weight: the score projection.",
            ("model_dim",),
            _BF16,
            LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "res_norm_weight": _tensor(
            "self_attention_res_norm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "in_norm_weight": _tensor(
            "input_layernorm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "in_weight": _bf16_linear(
            "in_proj_qkvgfab's weight on this rank: q, k, v, the output gate, f_a, b, padding rows.",
            "in_rows",
            "model_dim",
        ),
        "fb_weight": _bf16_linear("f_b_proj's weight on this rank.", "proj", HEAD_DIM),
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
            # drawn positive, so that every timed token steps a state: the zero output of a slot <= 0 is the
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
            description="Added to every mean square: the scored rows', the mix's and the output's.",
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
            dtype=DTypeSpec(same_as_tensor="prefix"),
            # a projection's output a bf16 step off moves the recurrence's inputs by 2**-8 of their size; vLLM's
            # own test of the launch against its ops asks a cosine of 0.9999 (37 dB)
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
    reference=KimiK3KdaPreReference(),
    baseline=KimiK3KdaPreBaseline(),
)

# The fp8 in-projection's bounds. The mixed rows x are quantized per token, by a scale from each row's |max|: a
# kernel's x a bf16 step from the reference's (its own sums of the mix and the norm) moves an element's fp8 code
# where it lies next to a rounding boundary (one in 16 to 32 of such elements), and where the step is the row's
# |max|, the row's scale and with it most of the row's codes. In the reference's arithmetic at Kimi-K3's widths
# (5 rows, the contract's inputs, 10 draws): 2e-4 of x's elements a step off, core 50 dB and the states 58 dB
# and more; one row's |max| a step off, core 33.2 to 37.5 dB, the states 34.0 to 43.1 dB (over 10 rows 3 dB
# more). Wrong kernels: x not quantized (the bf16 rows against the dequantized weight), core 28.6 to 29.8 dB, the
# recurrent states 28.2 to 32.6 dB; quantized toward zero, core 21 to 23 dB.
_FP8_CORE, _FP8_STATE = SqnrBound(min_sqnr_db=32.0), SqnrBound(min_sqnr_db=32.0)


def _with_fp8_in_proj(contract: OpContract) -> OpContract:
    """The contract whose in-projection is vLLM's fp8_per_channel linear (Kimi-K3's daily recipe)."""
    inputs = {}
    for name, spec in contract.inputs.items():
        if name == "states":
            inputs[name] = spec.model_copy(update={"error_bounds": ((None, _FP8_STATE),)})
            continue
        if name != "in_weight":
            inputs[name] = spec
            continue
        inputs[name] = _tensor(
            "in_proj_qkvgfab's weight on this rank as vLLM quantizes it, float8_e4m3fn, each row by its in_scale "
            "(its padding rows zero): q, k, v, the output gate, f_a, b, padding rows.",
            ("in_rows", "model_dim"),
            DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            weight=True,
        )
        inputs["in_scale"] = _tensor(
            "in_weight's dequantization scale, a row's (vLLM's weight_scale, max |row| / 448).",
            ("in_rows", 1),
            _FP32,
            # in_weight's rows are N(0, 1) codes: weights about LeCun normal, 2**-6.5 at model_dim 7168
            LogUniformDistribution(log2_lo=-7, log2_hi=-6),
            weight=True,
        )

    def shuffled(is_shuffled: bool) -> LayoutFact:
        return LayoutFact(location="tensor_attr", name="in_weight.is_shuffled", expected_value=is_shuffled)

    variants = contract.layout_variants.by_name
    by_name = {
        "row_major": LayoutVariant(detect_facts=(*variants["row_major"].detect_facts, shuffled(False))),
        # vLLM's: the states its pool's rows, in_weight held for aiter's preshuffled GEMM
        "strided_rows_shuffled_16x16": LayoutVariant(
            layouts={**variants["strided_rows"].layouts, "in_weight": Preshuffle(tile=(16, 16))},
            detect_facts=(*variants["strided_rows"].detect_facts, shuffled(True)),
        ),
    }
    fields = {name: getattr(contract, name) for name in type(contract).model_fields}
    fields.update(
        contract_id="kimi_k3_kda_pre_fp8@1.0",
        description=contract.description
        + " The in-projection is vLLM's fp8_per_channel linear: x (bf16) is quantized per token, s = max(max |x|, "
        "1e-10) * (1 / 448) in float32 and xq = float8_e4m3fn(clamp(x * (1 / s), -448, 448)), the reciprocal and "
        "the product each rounded to float32; its row r is ((xq in_weight^T, the products summed in float32) * s) "
        "* in_scale[r], each product rounded to float32, then rounded to bf16.",
        inputs=inputs,
        outputs={"core": contract.outputs["core"].model_copy(update={"error_bounds": ((None, _FP8_CORE),)})},
        layout_variants=LayoutVariantsSpec(by_name=by_name),
        reference=KimiK3KdaPreFp8Reference(),
        baseline=KimiK3KdaPreFp8Baseline(),
    )
    return OpContract(**fields)


KIMI_K3_KDA_PRE_FP8 = _with_fp8_in_proj(KIMI_K3_KDA_PRE)

CONTRACTS = (KIMI_K3_KDA_PRE, KIMI_K3_KDA_PRE_FP8)
