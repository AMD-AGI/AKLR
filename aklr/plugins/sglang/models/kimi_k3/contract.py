# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's layers on one rank of its TP group: the MoE from hidden_states to the two partial
sums its fused front path all-reduces, Kimi-K3.1's fp32 MoE front GEMM as sglang's _k3_bf16_gemm
runs it, its decode MoE from its input to its experts', its routed experts on the MXFP8 input sglang's
row-sharded front gathers, and the MLA layers' value absorption and prefill attention, each with the
output gate, the query of their target verify under DCP, and that verify's head exchange.

A model is a scenario: Kimi-K3 at TP8 is model_dim 7168, latent_dim 3584, n_routed 896, topk
16, inter_dim 384 and shared_inter_dim 768, and 12 MLA heads (96 over the DCP group)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    ATTENTION_FP8_SNR,
    DTYPE_TRAITS,
    GEMM_BF16_SNR,
    GEMM_FP16_SNR,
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
    tolerance,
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
    KimiK3DcpVerifyExchangeBaseline,
    KimiK3LatentMoeBaseline,
    KimiK3MlaPrefillGateBaseline,
    KimiK3MlaVcOutputGateBaseline,
    KimiK3MlaVerifyQBaseline,
    KimiK3MoeFrontGemmBaseline,
    KimiK3MoeFrontSharedBaseline,
    KimiK3MoeFusedFrontBaseline,
    KimiK3MoeFusedFrontSortedBaseline,
)
from aklr.plugins.sglang.models.kimi_k3.reference import (
    KimiK3DcpVerifyExchangeReference,
    KimiK3LatentMoeReference,
    KimiK3MlaPrefillGateReference,
    KimiK3MlaVcOutputGateReference,
    KimiK3MlaVerifyQReference,
    KimiK3MoeFrontGemmReference,
    KimiK3MoeFrontSharedReference,
    KimiK3MoeFusedFrontReference,
    KimiK3MoeFusedFrontSortedReference,
    KimiK3RoutedMoeMxfp8Reference,
)
from aklr.plugins.sglang.models.kimi_k3.routed_baseline import KimiK3RoutedMoeMxfp8Baseline

__all__ = [
    "CONTRACTS",
    "KIMI_K3_DCP_VERIFY_EXCHANGE",
    "KIMI_K3_LATENT_MOE",
    "KIMI_K3_MLA_PREFILL_GATE",
    "KIMI_K3_MLA_VC_OUTPUT_GATE",
    "KIMI_K3_MLA_VERIFY_Q",
    "KIMI_K3_MOE_FRONT_GEMM",
    "KIMI_K3_MOE_FRONT_SHARED",
    "KIMI_K3_MOE_FUSED_FRONT",
    "KIMI_K3_MOE_FUSED_FRONT_SORTED",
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

# Kimi-K3.1's MoE front on sglang 1.0.0 (KimiK3MoE._fused_front off an fp32 front): _k3_bf16_gemm offers it
# to aiter's FlyDSL tile first (k3_bf16_gemm_hip, by aiter's bf16 GEMM table), and where aiter declines (always at
# 129-512 rows) runs torch.mm. Not gemm@1.0, whose baseline is aiter's gemm_a16w16: this op's baseline is that
# function, the tile at some row counts and the torch call at others.
KIMI_K3_MOE_FRONT_GEMM = OpContract(
    contract_id="kimi_k3_moe_front_gemm@1.0",
    description=(
        "Kimi-K3's merged MoE front in fp32, sglang's _k3_bf16_gemm into an fp32 output: out = x @ weight.T, "
        "weight the [shared gate_up | router | latent down] rows of bf16 values, as torch.mm(x, weight.t(), "
        "out=out, out_dtype=torch.float32)"
    ),
    op_type="kimi_k3",
    axes={
        "m": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n": axis("Front columns: 2 shared_inter_dim + n_routed + latent_dim.", 16, 65536, multiple_of=16),
        "k": axis("Hidden size.", 256, 16384, multiple_of=256),
    },
    inputs={
        "x": TensorSpec(
            description="hidden_states, one row a token.",
            shape=("m", "k"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="The merged front weight (KimiK3MoE._front_w), one row an output column.",
            shape=("n", "k"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="x @ weight.T in fp32: the shared experts' gate_up, the router's logits, the latent input.",
            shape=("m", "n"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,), default=DType.FLOAT32, param_name="out_dtype"),
            # gemm@1.0's bound for an output wider than bf16
            error_bounds=GEMM_FP16_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3MoeFrontGemmReference(),
    baseline=KimiK3MoeFrontGemmBaseline(),
)


def _situ_beta(description: str) -> ScalarSpec:
    # Kimi-K3's are 4 and 25. The kernel scales each tanh by its beta and their product: up to 2**8 neither
    # exp(-2 g / beta) rounds to 1 for a gate of unit size nor the product leaves float32. Narrower than the
    # front contracts' (1e-3, 1e6): their kernels take tanh's series below |x| = 2**-5, this one's (1 - e) / (1 + e)
    # cancels as beta grows
    return ScalarSpec(description=description, dtype=DType.FLOAT32, interval=(2.0**-4, 2.0**8))


# Kimi-K3.1's prefill on sglang 1.0.0: from 2048 tokens its MoE runs sglang's own gfx950 A8W4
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
            description="Routing weight of each chosen expert: the router's, positive (sigmoid scores, normalized).",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # stage 2 writes each route's row as MXFP6 and the reduction weighs them: routes of weights of one sign
            # keep e2m3's relative error in their sum, where weights of both signs could cancel a row to its rounding
            distribution=LogUniformDistribution(log2_lo="-12", log2_hi="2"),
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
            # the bound of every MoE contract on an MXFP8 input (aiter's fused_moe, mega_moe)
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

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value

# what kimi_k3_moe_front_shared and kimi_k3_moe_fused_front share of the float32 front output sglang 1.0.0's
# ROCm decode path splits, a row [gate | up | router logits | latent], gate and up shared_inter_dim wide: its axes,
# attributes and inputs, and the routed input and routing it gives the experts
_FRONT_AXES = {
    "n_tokens": axis("Tokens in this call.", 1, 1024, is_var=True),
    "shared_inter_dim": axis("The shared experts' intermediate width on this rank.", 8, 8192),
    "n_routed": axis("Routed experts: Kimi-K3's 896.", 896, 896),
    "latent_dim": axis("The routed experts' input width.", 8, 16384),
    "front_cols": derived_axis(
        "The front output's columns: gate, up, router logits, latent.",
        "2 * shared_inter_dim + n_routed + latent_dim",
    ),
    "topk": axis("Experts per token: Kimi-K3's 16.", 16, 16),
}
_FRONT_ATTRS = {
    "renormalize": attr(
        "Whether the weights are divided by their sum.",
        True,
        False,
        param_name="renormalize",
        abbrev="renorm",
    ),
}
_FRONT_INPUTS = {
    "front": TensorSpec(
        description="The front GEMM's float32 output: each token's gate, up, router logits and latent input.",
        shape=("n_tokens", "front_cols"),
        dtype=_FP32,
        # with biases of the model's size (below) two experts' ranking values can be within the sigmoids' error
        # of each other, which the reference's check lets rank either way
        distribution=FiniteDistribution(),
    ),
    "correction_bias": TensorSpec(
        description="Per-expert bias added to the sigmoids for ranking only.",
        shape=("n_routed",),
        dtype=_FP32,
        # about 0.02 across, Kimi-K3's spread
        distribution=LecunNormalDistribution(fan_in="3 * n_routed"),
        lifetime="weight",
    ),
    "beta": ScalarSpec(
        description="The gate's soft cap.", dtype=DType.FLOAT32, interval=(1e-3, 1e6), default=4.0
    ),
    "linear_beta": ScalarSpec(
        description="The up projection's soft cap.",
        dtype=DType.FLOAT32,
        interval=(1e-3, 1e6),
        default=25.0,
    ),
    "routed_scaling_factor": ScalarSpec(
        description="Multiplies every weight.",
        dtype=DType.FLOAT32,
        interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
        default=1.0,
    ),
}
_ROUTING_OUTPUTS = {
    "routed_input": TensorSpec(
        description="The latent input rounded to bf16 (nearest even).",
        shape=("n_tokens", "latent_dim"),
        dtype=_BF16,
        error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
    "topk_weights": TensorSpec(
        description="Per token: the winners' sigmoids, renormalized and scaled, highest ranking first.",
        shape=("n_tokens", "topk"),
        dtype=_FP32,
        error_bounds=ToleranceBound(absolute_tolerance=1e-6, relative_tolerance=1e-5),
    ),
    "topk_ids": TensorSpec(
        description="Per token: the 16 experts of highest ranking value, highest first.",
        shape=("n_tokens", "topk"),
        dtype=DTypeSpec(any_of=(DType.INT32,)),
        # the reference's check lets experts within its slack of each other rank either way, then bit for bit
        error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
}


KIMI_K3_MOE_FRONT_SHARED = OpContract(
    contract_id="kimi_k3_moe_front_shared@1.0",
    description=(
        "What Kimi-K3's MoE does with its float32 front output between the front GEMM and the experts on sglang "
        "1.0.0's ROCm decode path, in one call where sglang makes three (situ_and_mul with the routed input's cast "
        "riding it, route_radix4, and the bf16 GEMM of the SiTU product): front's row is [gate | up | router "
        "logits | latent], gate and up shared_inter_dim wide. shared_out = bf16(act @ shared_w2.T), act = "
        "bf16(beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta)) summed in float32; "
        "routed_input = bf16(latent); topk_ids the 16 experts of highest sigmoid(logit) + correction_bias, "
        "highest first (equal values in aiter's wave64 traversal order, a NaN below every number), topk_weights "
        "their sigmoids times routed_scaling_factor, divided by their sum when renormalize."
    ),
    op_type="kimi_k3",
    axes={
        **_FRONT_AXES,
        "model_dim": axis("The down projection's outputs: the hidden size.", 16, 65536, multiple_of=16),
    },
    attrs=dict(_FRONT_ATTRS),
    inputs={
        "front": _FRONT_INPUTS["front"],
        "correction_bias": _FRONT_INPUTS["correction_bias"],
        "shared_w2": TensorSpec(
            description="The shared experts' down projection on this rank, one row an output column.",
            shape=("model_dim", "shared_inter_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="shared_inter_dim"),
            lifetime="weight",
        ),
        **{name: _FRONT_INPUTS[name] for name in ("beta", "linear_beta", "routed_scaling_factor")},
    },
    outputs={
        "shared_out": TensorSpec(
            description="The shared experts' output on this rank per token, before the group's sum.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
        **_ROUTING_OUTPUTS,
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3MoeFrontSharedReference(),
    baseline=KimiK3MoeFrontSharedBaseline(),
)

_SHARED = KIMI_K3_MOE_FRONT_SHARED

KIMI_K3_MOE_FUSED_FRONT = OpContract(
    contract_id="kimi_k3_moe_fused_front@1.0",
    description=(
        "Kimi-K3's MoE from its input to its experts' on sglang 1.0.0's ROCm decode path, in one call where sglang "
        "makes two with AKLR on (its fp32 front GEMM, then kimi_k3_moe_front_shared): front = float32(x @ "
        "front_weight.T), a row [gate | up | router logits | latent], gate and up shared_inter_dim wide. shared_out, "
        "routed_input, topk_ids and topk_weights are kimi_k3_moe_front_shared's of that front. A kernel sums the "
        "front in its own order, which is all it may differ from sglang's two launches by: the outputs are held to "
        "a GEMM's bounds, and the reference's check holds a token's routing to the ranking values within its "
        "slack."
    ),
    op_type="kimi_k3",
    axes={
        **{
            name: _SHARED.axes[name]
            for name in (
                "n_tokens",
                "shared_inter_dim",
                "n_routed",
                "latent_dim",
                "front_cols",
                "topk",
                "model_dim",
            )
        },
    },
    attrs=dict(_FRONT_ATTRS),
    inputs={
        "x": TensorSpec(
            description="hidden_states, one row a token: the MLP's normalized input.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "front_weight": TensorSpec(
            description="The merged front weight (KimiK3MoE._front_w): the gate, up, router and latent rows.",
            shape=("front_cols", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "correction_bias": _FRONT_INPUTS["correction_bias"],
        "shared_w2": _SHARED.inputs["shared_w2"],
        **{name: _FRONT_INPUTS[name] for name in ("beta", "linear_beta", "routed_scaling_factor")},
    },
    outputs={
        "shared_out": TensorSpec(
            description="The shared experts' output on this rank per token, before the group's sum.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
        "routed_input": TensorSpec(
            description="The latent input rounded to bf16 (nearest even), token after token.",
            shape=("n_tokens", "latent_dim"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
        "topk_weights": TensorSpec(
            description="Per token: the winners' sigmoids, renormalized and scaled, highest ranking first.",
            shape=("n_tokens", "topk"),
            dtype=_FP32,
            # of logits the kernel sums in its own order: the common float32 tolerance, as vLLM's front with the
            # same sums
            error_bounds=tolerance(DType.FLOAT32),
        ),
        "topk_ids": _ROUTING_OUTPUTS["topk_ids"],
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3MoeFusedFrontReference(),
    baseline=KimiK3MoeFusedFrontBaseline(),
)

_FUSED = KIMI_K3_MOE_FUSED_FRONT
_I32 = DTypeSpec(any_of=(DType.INT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# 16-row blocks of aiter's BM = 16 sort of the routes (aiter.presorted_moe.aux_sort_capacity): every route, and
# 15 padding rows for each expert that can be active
_SORT_BLOCKS = "ceil_div(n_tokens * topk + min(n_routed, n_tokens * topk) * 15, 16)"

KIMI_K3_MOE_FUSED_FRONT_SORTED = OpContract(
    contract_id="kimi_k3_moe_fused_front_sorted@1.0",
    description=(
        "kimi_k3_moe_fused_front and what aiter's routed experts launch a sort for, in one call: where aiter runs "
        "Kimi-K3's experts on its BM = 16 kernels (sglang 1.0.0's ROCm decode path at 16 rows or fewer and from 65 "
        "rows), its fused_moe first sorts the routes by expert and zeroes the experts' output, in one launch or "
        "two, unless a caller registered that sort (aiter.presorted_moe). shared_out, routed_input, topk_ids and "
        "topk_weights are kimi_k3_moe_fused_front's. moe_out is zero. The six sorted arrays are aiter's sort of "
        "topk_ids and topk_weights as this call wrote them: the experts in use ascending, each one's routes in "
        "rows from a multiple of 16 on and padding rows up to the next one (token n_tokens, weight 0); a row is "
        "sorted_token_ids = token | slot << 24, sorted_weights the route's weight, m_indices the token; "
        "sorted_expert_ids has the expert of each 16-row block in use, reverse_sorted the row of route token * "
        "topk + slot, num_valid_ids the rows in use and n_tokens. The order of an expert's routes among its rows "
        "is the kernel's (aiter's own sort leaves it to a race), and what lies past the rows in use is not read: "
        "the reference's check accepts any such sort."
    ),
    op_type="kimi_k3",
    axes={
        **_FUSED.axes,
        "n_routes": axis("Routes: a token's topk experts.", 16, 16384, multiple_of=16, is_var=True),
        "sort_blocks": axis("16-row blocks of the sorted arrays.", 16, 1864, is_var=True),
        "sort_rows": axis("Rows of the sorted arrays.", 256, 29824, multiple_of=16, is_var=True),
        "sort_counts": axis("num_valid_ids' two counts.", 2, 2),
    },
    constraints=(
        "n_routes == n_tokens * topk",
        f"sort_blocks == {_SORT_BLOCKS}",
        "sort_rows == sort_blocks * 16",
    ),
    attrs=dict(_FUSED.attrs),
    inputs=dict(_FUSED.inputs),
    outputs={
        **_FUSED.outputs,
        "moe_out": TensorSpec(
            description="The routed experts' output rows, zeroed: aiter's second stage accumulates into them.",
            shape=("n_tokens", "latent_dim"),
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
        "sorted_token_ids": TensorSpec(
            description="Per sorted row: token | slot << 24 of its route; n_tokens in a padding row.",
            shape=("sort_rows",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
        "sorted_weights": TensorSpec(
            description="Per sorted row: its route's weight of topk_weights, to the bit; 0 in a padding row.",
            shape=("sort_rows",),
            dtype=_FP32,
            error_bounds=_EXACT,
        ),
        "sorted_expert_ids": TensorSpec(
            description="Per 16-row block in use: its expert.",
            shape=("sort_blocks",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
        "num_valid_ids": TensorSpec(
            description="The sorted rows in use (padding rows counted), then n_tokens.",
            shape=("sort_counts",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
        "m_indices": TensorSpec(
            description="Per sorted row: its route's token; n_tokens in a padding row.",
            shape=("sort_rows",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
        "reverse_sorted": TensorSpec(
            description="Per route token * topk + slot: its sorted row.",
            shape=("n_routes",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3MoeFusedFrontSortedReference(),
    baseline=KimiK3MoeFusedFrontSortedBaseline(),
)


KIMI_K3_DCP_VERIFY_EXCHANGE = OpContract(
    contract_id="kimi_k3_dcp_verify_exchange@1.0",
    description=(
        "The head exchange of Kimi-K3's absorbed MLA target verify under decode context parallelism on the "
        "aiter backend, as sglang masks the asm cp round-robin kernel's empty shards and merges the partials "
        "(dcp_a2a_lse_reduce: pack, all-to-all, LSE combine), on one rank of the DCP group. Every rank r calls "
        "the op once, with its own part, lse and empty. Where rank s's empty[t] holds, its partials of row t "
        "are taken as 0 and its LSEs as -1e30. For rank r's heads h (r * heads_per_rank ..) and each row t: "
        "l_s = rank s's LSE of (t, h) after its mask, NaN and +inf taken as -inf; m = the maximum over s, 0 "
        "where all are -inf; w_s = exp(l_s - m) (exp2 where base_e is false); v = (the sum over s, in rank "
        "order, of w_s * part_s[t, h]) / max(the sum over s of w_s, 1), in float32. out[t, h - r * "
        "heads_per_rank] = bf16(v); with a gate, bf16(bf16(v) * bf16(sigmoid(gate[t, h - r * "
        "heads_per_rank]))), as the o_proj wrapper's output gate rounds."
    ),
    op_type="kimi_k3",
    axes={
        "n_tokens": axis("Rows of the verify step, the same on every rank.", 1, 65536, is_var=True),
        "n_heads": axis("Heads every rank attends with: the group's.", 1, 1024),
        "head_dim": axis(
            "Columns of a head's partial: the latent's, or the value's where every head is projected first.",
            64,
            1024,
            multiple_of=64,
        ),
        "heads_per_rank": derived_axis(
            "Heads a rank combines: rank r's are r * heads_per_rank on.", "n_heads // tp_size"
        ),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the DCP group, Kimi-K3's TP group.", 1, 2, 4, 8, default=1, param_name="tp_size"
        ),
        "base_e": attr(
            "Whether the LSEs are natural logarithms (else base 2).",
            True,
            False,
            default=True,
            param_name="base_e",
            abbrev="e",
        ),
        "has_gate": attr(
            "Whether a gate is passed: the merged values gated.", False, True, default=False, abbrev="gate"
        ),
    },
    constraints=("n_heads % tp_size == 0",),
    inputs={
        "part": TensorSpec(
            description="This rank's partial output of every head over its shard of the KV cache.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "lse": TensorSpec(
            description="This rank's log-sum-exp of every head's partial over its shard.",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
        ),
        "empty": TensorSpec(
            description="The rows whose shard of the KV cache on this rank is empty (the backend's cprr_empty_rows).",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.BOOL,)),
            distribution=IntRangeDistribution(lo=0, hi=1),
        ),
        "gate": TensorSpec(
            description="g_proj's output on this rank: the gate logits of its heads' values.",
            shape=("n_tokens", "heads_per_rank", "head_dim"),
            # an optional tensor names its dtypes
            dtype=_BF16,
            present_when="has_gate",
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's heads merged over the group's shards (gated, o_proj's input).",
            shape=("n_tokens", "heads_per_rank", "head_dim"),
            dtype=_BF16,
            # a bf16 rounding of a float32 weighted sum (two more with the gate) whose weights a kernel's exp
            # may take an ulp apart
            error_bounds=tolerance(DType.BFLOAT16),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3DcpVerifyExchangeReference(),
    baseline=KimiK3DcpVerifyExchangeBaseline(),
)

CONTRACTS = (
    KIMI_K3_LATENT_MOE,
    KIMI_K3_MOE_FRONT_GEMM,
    KIMI_K3_ROUTED_MOE_MXFP8,
    KIMI_K3_MLA_VC_OUTPUT_GATE,
    KIMI_K3_MLA_PREFILL_GATE,
    KIMI_K3_MLA_VERIFY_Q,
    KIMI_K3_DCP_VERIFY_EXCHANGE,
    KIMI_K3_MOE_FRONT_SHARED,
    KIMI_K3_MOE_FUSED_FRONT,
    KIMI_K3_MOE_FUSED_FRONT_SORTED,
)
