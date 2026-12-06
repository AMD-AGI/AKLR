# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's layers on one rank of its TP group: the MoE from hidden_states to the two partial
sums its fused front path all-reduces, Kimi-K3.1's routed experts on the MXFP8 input sglang's
row-sharded front gathers, and the MLA layers' value absorption and prefill attention, each with
the output gate.

A model is a scenario: Kimi-K3 at TP8 is model_dim 7168, latent_dim 3584, n_routed 896, topk
16, inter_dim 384 and shared_inter_dim 768, and 12 MLA heads."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    ATTENTION_FP8_SNR,
    DTYPE_TRAITS,
    MOE_MXFP8_SNR,
    BoundedCuSeqlensDistribution,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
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
from aklr.plugins.sglang.models.kimi_k3.baseline import (
    KimiK3LatentMoeBaseline,
    KimiK3MlaPrefillGateBaseline,
    KimiK3MlaVcOutputGateBaseline,
    KimiK3MlaVerifyQBaseline,
    KimiK3RoutedMoeMxfp8Baseline,
)
from aklr.plugins.sglang.models.kimi_k3.reference import (
    KimiK3LatentMoeReference,
    KimiK3MlaPrefillGateReference,
    KimiK3MlaVcOutputGateReference,
    KimiK3MlaVerifyQReference,
    KimiK3RoutedMoeMxfp8Reference,
)

__all__ = [
    "CONTRACTS",
    "KIMI_K3_LATENT_MOE",
    "KIMI_K3_MLA_PREFILL_GATE",
    "KIMI_K3_MLA_VC_OUTPUT_GATE",
    "KIMI_K3_MLA_VERIFY_Q",
    "KIMI_K3_ROUTED_MOE_MXFP8",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_MXFP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    """MXFP4 block scales log-uniform over 2**-5 to 2**1 times 1 / sqrt(fan_in), as the
    other MXFP4 MoE ops draw them."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _facts(shuffled: bool, scale_rank: int) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": scale_rank}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


# row-major, or as sglang holds SiTU experts for aiter's a8w4 path: shuffle_weight_a16w4's
# gate-up-interleaved tiles, the scales shuffled 2-D (fused_moe's gate_up_interleaved)
_LAYOUTS = LayoutVariantsSpec(
    by_name={
        "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False, 3)),
        "gate_up_interleaved": LayoutVariant(
            layouts={
                "w1": GateUpInterleavedWeight(gate_up=True),
                "w2": GateUpInterleavedWeight(gate_up=False),
                "w1_scale": GateUpInterleavedScales(gate_up=True),
                "w2_scale": GateUpInterleavedScales(gate_up=False),
            },
            detect_facts=_facts(True, 2),
        ),
    }
)

_SITU = "situ(g, u) = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)"

KIMI_K3_LATENT_MOE = OpContract(
    contract_id="kimi_k3_latent_moe@1.0",
    description=(
        "sglang's KimiK3MoE._forward_fused on one rank of its TP group, up to its all-reduce: "
        "front = hidden_states front_weight^T rounded to bf16, split into the shared experts' "
        "gate and up rows, the router's logits and the latent input; each token's topk "
        "experts by sigmoid(logit) + correction_bias, weighed by their sigmoid scores "
        "renormalized; each routed expert down(situ(gate(z), up(z))) of its MXFP4 weights on "
        "the latent input z, its two linears taking their inputs in MXFP8 (aiter's a8w4), "
        f"{_SITU}; latent is the routed experts' weighed sum and shared the shared experts' "
        "down projection of situ(gate, up), both this rank's share, which the TP group sums "
        "after the call"
    ),
    op_type="kimi_k3",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 256, 16384, multiple_of=256),
        "latent_dim": axis("The routed experts' hidden size.", 256, 16384, multiple_of=256),
        "n_routed": axis("Routed experts: the router's rows.", 32, 1024, multiple_of=32),
        "inter_dim": axis("Routed expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "shared_inter_dim": axis(
            "Shared experts' intermediate size on this rank.", 128, 16384, multiple_of=128
        ),
        "shared_gate_up_rows": derived_axis(
            "front_weight's shared rows: gate, then up.", "2 * shared_inter_dim"
        ),
        "front_rows": derived_axis(
            "front_weight rows: shared gate and up, router, latent input.",
            "2 * shared_inter_dim + n_routed + latent_dim",
        ),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "latent_blocks": derived_axis("w1 scale columns.", "latent_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={"topk": attr("Routed experts per token.", 16, param_name="topk")},
    constraints=("topk <= n_routed",),
    inputs={
        "hidden_states": TensorSpec(
            description="The MoE's input: post_attention_layernorm's output.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "front_weight": TensorSpec(
            description=(
                "sglang's merged front: the shared experts' gate_up_proj (gate rows, then up "
                "rows), the gate's router rows and routed_expert_down_proj, concatenated."
            ),
            shape=("front_rows", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description="Added to the scores to pick experts; never weighs them.",
            shape=("n_routed",),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # about 0.02 across, Kimi-K3's spread
            distribution=LecunNormalDistribution(fan_in="3 * n_routed"),
            lifetime="weight",
        ),
        "w1": TensorSpec(
            description="Gate-up projection per routed expert: gate rows, then up rows.",
            shape=("n_routed", "gate_up_rows", "latent_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_routed", "gate_up_rows", "latent_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("latent_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per routed expert.",
            shape=("n_routed", "latent_dim", "inter_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_routed", "latent_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "shared_w2": TensorSpec(
            description="The shared experts' down projection on this rank.",
            shape=("model_dim", "shared_inter_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="shared_inter_dim"),
            lifetime="weight",
        ),
    },
    outputs={
        "latent": TensorSpec(
            description="The routed experts' weighed sum on this rank, in the latent space.",
            shape=("n_tokens", "latent_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states"),
            error_bounds=MOE_MXFP8_SNR,
        ),
        "shared": TensorSpec(
            description="The shared experts' output on this rank.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states"),
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        ),
    },
    layout_variants=_LAYOUTS,
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3LatentMoeReference(),
    baseline=KimiK3LatentMoeBaseline(),
)


def _situ_beta(description: str) -> ScalarSpec:
    return ScalarSpec(
        description=description,
        dtype=DType.FLOAT32,
        interval=(2.0**-126, DTYPE_TRAITS["float32"].largest_finite_value),
    )


# Kimi-K3.1's prefill on sglang 0.5.24.dev809: from 2048 tokens its MoE runs sglang's own gfx950 A8W4
# experts, and the row-sharded front (SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT=1) hands them the
# gathered input already through quant_mxfp8; fused_moe's bf16 input does not describe that call
KIMI_K3_ROUTED_MOE_MXFP8 = OpContract(
    contract_id="kimi_k3_routed_moe_mxfp8@1.0",
    description=(
        "sglang's k3_a8w4_moe on an input already through its quant_mxfp8, as Kimi-K3's row-sharded front hands it "
        "the gathered rows (a_mx): each token through its topk routed experts, down(situv2(gate(x), up(x))) of their "
        "MXFP4 weights on x = a * a_scale (one e8m0 scale per 1 x 32 of a row, rows in token order), the gated "
        "product rounded to bf16 and then to MXFP8 before the down projection, weighed by its routing weight in "
        "stage 2 and summed. situv2(g, u) = beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta)"
    ),
    op_type="kimi_k3",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "latent_dim": axis("The routed experts' hidden size.", 256, 16384, multiple_of=256),
        "n_routed": axis("Routed experts.", 1, 1024),
        "topk": axis("Routed experts per token.", 1, 32),
        "inter_dim": axis("Routed expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "latent_blocks": derived_axis("a_scale and w1 scale columns.", "latent_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    constraints=("topk <= n_routed",),
    inputs={
        "a": TensorSpec(
            description="The routed input's MXFP8 elements, one row a token.",
            shape=("n_tokens", "latent_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
        ),
        "a_scale": TensorSpec(
            description="a's e8m0 scale per 1 x 32 block, rows in token order (quant_mxfp8's, not sorted).",
            shape=("n_tokens", "latent_blocks"),
            dtype=_E8M0,
            # about what an activation of unit magnitude takes: its block maximum over e4m3's 448
            distribution=LogUniformDistribution(log2_lo="-10", log2_hi="-5"),
        ),
        "topk_ids": TensorSpec(
            description="Chosen experts per token, distinct within a row.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo="0", hi="n_routed - 1", distinct=True),
        ),
        "topk_weights": TensorSpec(
            description="Routing weight of each chosen expert.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
        ),
        "w1": TensorSpec(
            description="Gate-up projection per routed expert: gate rows, then up rows.",
            shape=("n_routed", "gate_up_rows", "latent_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_routed", "gate_up_rows", "latent_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("latent_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per routed expert.",
            shape=("n_routed", "latent_dim", "inter_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_routed", "latent_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "beta": _situ_beta("SiTUv2 gate saturation."),
        "linear_beta": _situ_beta("SiTUv2 up saturation."),
    },
    outputs={
        "out": TensorSpec(
            description="The routed experts' weighed sum, in the latent space.",
            shape=("n_tokens", "latent_dim"),
            dtype=_BF16.model_copy(update={"param_name": "out_dtype"}),
            # past 1024 tokens the kernel stores each route's down row as MXFP6 (e2m3, 1 x 64) before the sum,
            # which the reference keeps fp32: 30.5 dB from that alone (K3.1's shape, CPU)
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    layout_variants=_LAYOUTS,
    # stage 2 sums the routes in any order
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3RoutedMoeMxfp8Reference(),
    baseline=KimiK3RoutedMoeMxfp8Baseline(),
)

_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)

KIMI_K3_MLA_VC_OUTPUT_GATE = OpContract(
    contract_id="kimi_k3_mla_vc_output_gate@1.0",
    description=(
        "Kimi-K3's MLA absorbed attention output to o_proj's input, as sglang's "
        "rocm_absorb_v_bmm and its output gate do it: per head, latent vc_weight^T rounded to "
        "bf16, times sigmoid(gate) rounded to bf16, the product rounded to bf16, the heads "
        "flattened"
    ),
    op_type="kimi_k3",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "v_head_dim": axis("Value head size.", 32, 512, multiple_of=32),
        "gate_dim": derived_axis("Gate and output width.", "n_heads * v_head_dim"),
    },
    inputs={
        "latent": TensorSpec(
            description="The attention output per head: 512 latent values.",
            shape=("n_tokens", "n_heads", 512),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "vc_weight": TensorSpec(
            description="Per head, kv_b_proj's value rows: v_head_dim rows of 512 latent values.",
            shape=("n_heads", "v_head_dim", 512),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=512),
            lifetime="weight",
        ),
        "gate": TensorSpec(
            description="g_proj's output: the gate logits, heads flattened.",
            shape=("n_tokens", "gate_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "output": TensorSpec(
            description="o_proj's input: the gated values, heads flattened.",
            shape=("n_tokens", "gate_dim"),
            dtype=DTypeSpec(same_as_tensor="latent"),
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3MlaVcOutputGateReference(),
    baseline=KimiK3MlaVcOutputGateBaseline(),
)

KIMI_K3_MLA_PREFILL_GATE = OpContract(
    contract_id="kimi_k3_mla_prefill_gate@1.0",
    description=(
        "sglang's forward_normal_core for a Kimi-K3 MLA layer's prefill without cached prefix, "
        "up to o_proj: each sequence of qo_indptr attends causally to itself, query i to keys "
        "0..i, scores q . k * sm_scale over 192 values; the softmax-weighted values, rounded "
        "to bf16, times sigmoid(gate) rounded to bf16, the product rounded to bf16, heads "
        "flattened"
    ),
    op_type="kimi_k3",
    axes={
        "n_tokens": axis("Tokens in this prefill.", 1, 65536, is_var=True),
        "n_offsets": axis("Offsets in qo_indptr: one more than the sequences.", 2, 2049, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "gate_dim": derived_axis("Gate and output width.", "n_heads * 128"),
    },
    attrs={
        "max_seq_len": attr(
            "The longest sequence.",
            8192,
            1024,
            2048,
            3072,
            4096,
            5120,
            6144,
            7168,
            default=8192,
            param_name="max_seq_len",
        ),
    },
    constraints=(
        # n_offsets - 1 sequences, the longest max_seq_len tokens
        "n_tokens >= n_offsets + max_seq_len - 2",
        "n_tokens <= (n_offsets - 1) * max_seq_len",
    ),
    inputs={
        "q": TensorSpec(
            description="Queries per head: 128 nope values, then 64 rope ones.",
            shape=("n_tokens", "n_heads", 192),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "k": TensorSpec(
            description="Keys per head: 128 nope values, then 64 rope ones.",
            shape=("n_tokens", "n_heads", 192),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "v": TensorSpec(
            description="Values per head.",
            shape=("n_tokens", "n_heads", 128),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "gate": TensorSpec(
            description="g_proj's output: the gate logits, heads flattened.",
            shape=("n_tokens", "gate_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "qo_indptr": TensorSpec(
            description="Where each sequence starts, then where the last one ends.",
            shape=("n_offsets",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=BoundedCuSeqlensDistribution(total="n_tokens", max_seqlen="max_seq_len"),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score: Kimi-K3's 192**-0.5.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=192**-0.5,
        ),
    },
    outputs={
        "output": TensorSpec(
            description="o_proj's input: the gated attention, heads flattened.",
            shape=("n_tokens", "gate_dim"),
            dtype=DTypeSpec(same_as_tensor="q"),
            # sglang's own path rounds Q, K and V to FP8: about 26 dB against this reference
            error_bounds=ATTENTION_FP8_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3MlaPrefillGateReference(),
    baseline=KimiK3MlaPrefillGateBaseline(),
)

KIMI_K3_MLA_VERIFY_Q = OpContract(
    contract_id="kimi_k3_mla_verify_q@1.0",
    description=(
        "The query of Kimi-K3's absorbed MLA target verify under DCP on the aiter backend, as "
        "sglang hands it to aiter's fp8 kernel: per token and head the 512 absorbed latent "
        "values, then the 64 rotated ones, each cast to float8_e4m3fn as torch casts it (to "
        "nearest, ties to even; past the type's range its NaN code), as "
        "forward_absorb_rocm_core's cat and the backend's cast leave them. With n_heads = "
        "n_rows / n_tokens heads a token, row t * n_heads + h of the operands is token t's head "
        "h, and head h of q from n_heads to the kernel's count repeats head h mod n_heads, as "
        "the backend's pad_heads tiles them"
    ),
    op_type="kimi_k3",
    axes={
        "n_tokens": axis("Tokens verified.", 1, 65536, is_var=True),
        "n_kernel_heads": axis("Heads of the fp8 kernel's query: a token's rows or more.", 1, 1024),
        "n_rows": axis(
            "Rows of the operands: a token's heads (every rank's under DCP), token after token.",
            1,
            1 << 24,
            is_var=True,
        ),
    },
    constraints=("n_rows % n_tokens == 0", "n_rows <= n_tokens * n_kernel_heads"),
    inputs={
        "q_nope": TensorSpec(
            description=(
                "Each head's query after the key absorption: 512 latent values; a unit middle dim, "
                "so that its rows may be apart by more than a row."
            ),
            shape=("n_rows", 1, 512),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "q_pe": TensorSpec(
            description=(
                "Each head's rotated query values; in sglang a column slice of the query "
                "projection, its rows 192 values apart."
            ),
            shape=("n_rows", 1, 64),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "q": TensorSpec(
            description="The latent values, then the rotated ones, in float8_e4m3fn, of head h mod n_heads.",
            shape=("n_tokens", "n_kernel_heads", 576),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        )
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(
                detect_facts=(LayoutFact(location="arg", name="storage", expected_value="row_major"),)
            ),
            # sglang's: the rotated values a column slice of the query projection
            "strided_rows": LayoutVariant(
                layouts={"q_nope": StridedRows(), "q_pe": StridedRows()},
                detect_facts=(LayoutFact(location="arg", name="storage", expected_value="strided_rows"),),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3MlaVerifyQReference(),
    baseline=KimiK3MlaVerifyQBaseline(),
)

CONTRACTS = (
    KIMI_K3_LATENT_MOE,
    KIMI_K3_ROUTED_MOE_MXFP8,
    KIMI_K3_MLA_VC_OUTPUT_GATE,
    KIMI_K3_MLA_PREFILL_GATE,
    KIMI_K3_MLA_VERIFY_Q,
)
