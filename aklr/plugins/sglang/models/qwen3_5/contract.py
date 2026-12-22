# Created by OpenAI
"""GDN convolution, recurrent state update, gated RMSNorm and grouped FP8 output; the
full-attention layers' gated decode attention over their FP8 or BF16 KV cache."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    BoundedCuSeqlensDistribution,
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    PaddedSlotsDistribution,
    PrefixCuSeqlensDistribution,
    SqnrBound,
    StridedRows,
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
from aklr.plugins.sglang.models.qwen3_5.baseline import (
    GatedAttentionDecodeBaseline,
    GatedAttentionDecodeBf16CacheBaseline,
    GatedAttentionDecodeGroupFp8QuantBaseline,
    GatedAttentionPrefillBaseline,
    GatedAttentionPrefillGroupFp8QuantBaseline,
    GdnDecodeBaseline,
    GdnDecodeGroupFp8QuantBaseline,
    GdnDecodeSlicedBaseline,
    GdnPrefillBaseline,
    GdnPrefillCoreBaseline,
    GdnPrefillGroupFp8QuantBaseline,
    GdnPrefillSigmoidGateBaseline,
    GdnReplayCommitBaseline,
    GdnReplayVerifyTokenFp8QuantBaseline,
    GdnSigmoidNormTokenFp8QuantBaseline,
    GdnVerifyBaseline,
    GdnVerifyGroupFp8QuantBaseline,
    GdnVerifyTokenFp8QuantBaseline,
)
from aklr.plugins.sglang.models.qwen3_5.reference import (
    ROTARY_DIM,
    GatedAttentionBf16CacheReference,
    GatedAttentionGroupFp8QuantReference,
    GatedAttentionReference,
    GdnDecodeGroupFp8QuantReference,
    GdnDecodeReference,
    GdnPrefillCoreReference,
    GdnPrefillGroupFp8QuantReference,
    GdnPrefillReference,
    GdnPrefillSigmoidGateReference,
    GdnReplayCommitReference,
    GdnReplayVerifyTokenFp8QuantReference,
    GdnSigmoidNormTokenFp8QuantReference,
    GdnVerifyGroupFp8QuantReference,
    GdnVerifyReference,
    GdnVerifyTokenFp8QuantReference,
)

__all__ = [
    "CONTRACTS",
    "GATED_ATTENTION_DECODE",
    "GATED_ATTENTION_DECODE_BF16_CACHE",
    "GATED_ATTENTION_DECODE_GROUP_FP8_QUANT",
    "GATED_ATTENTION_PREFILL",
    "GATED_ATTENTION_PREFILL_GROUP_FP8_QUANT",
    "GDN_DECODE",
    "GDN_DECODE_GROUP_FP8_QUANT",
    "GDN_PREFILL",
    "GDN_PREFILL_CORE",
    "GDN_PREFILL_GROUP_FP8_QUANT",
    "GDN_REPLAY_COMMIT",
    "GDN_PREFILL_SIGMOID_GATE",
    "GDN_REPLAY_VERIFY_TOKEN_FP8_QUANT",
    "GDN_SIGMOID_NORM_TOKEN_FP8_QUANT",
    "GDN_VERIFY",
    "GDN_VERIFY_GROUP_FP8_QUANT",
    "GDN_VERIFY_TOKEN_FP8_QUANT",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()


def _tensor(description, shape, dtype, *, mutable=False, bound=None, distribution=_FINITE):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        mutable=mutable,
        error_bounds=() if bound is None else bound,
    )


GDN_PREFILL_GROUP_FP8_QUANT = OpContract(
    contract_id="gdn_prefill_group_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        "Qwen3.5 GDN prefill from contiguous Q/K/V/Z and B/A projections. Each sequence "
        "uses its distinct cache_indices slot; fresh sequences ignore the slot's old values. "
        "Causal width-four SiLU convolution updates conv_state, Q and K are L2-normalized "
        "and rounded to BF16, and the gated delta recurrence updates FP32 delta_state "
        "in [value,key] order. BF16 attention output is gated RMS-normalized, rounded to "
        "BF16 and quantized per value head to E4M3FN, with scale=max(amax,1e-10)/448. "
        "Only the indexed state slots change. cu_seqlens partitions all tokens into "
        "positive sequences with actual maximum max_seq_len. Unindexed state slots and all "
        "other inputs are preserved."
    ),
    axes={
        "n_tokens": axis("Tokens in this prefill.", 1, 16384, is_var=True),
        "n_sequences": axis("Active state slots/sequences.", 1, 2047, is_var=True),
        "n_slots": axis("Allocated state slots.", 1, 2047, is_var=True, any_size=True),
        "n_v_heads": axis("Value heads on this rank.", 1, 16),
        "key_dim": axis("Key head width.", 16, 128),
        "value_dim": axis("FP8 group and value-head width.", 128, 128),
        "conv_dim": axis("Convolution channels.", 160, 3072),
        "value_width": derived_axis("Total value width.", "n_v_heads * value_dim"),
        "n_k_heads": derived_axis("Key heads on this rank.", "(conv_dim - value_width) // (2 * key_dim)"),
        "projection_dim": derived_axis("Q/K/V/Z projection width.", "conv_dim + value_width"),
        "gate_dim": derived_axis("B/A projection width.", "2 * n_v_heads"),
        "n_starts": axis("Sequence boundaries.", 2, 2048, is_var=True),
    },
    attrs={
        "max_seq_len": attr(
            "Actual maximum sequence length.",
            2048,
            2,
            256,
            512,
            1024,
            1025,
            4096,
            5000,
            5120,
            6144,
            8192,
            10000,
            10240,
            12288,
            14336,
            16384,
            default=2048,
            param_name="max_seq_len",
        ),
    },
    constraints=(
        "conv_dim > value_width",
        "(conv_dim - value_width) % (2 * key_dim) == 0",
        "n_k_heads >= 1",
        "n_k_heads <= 4",
        "n_v_heads % n_k_heads == 0",
        "n_slots >= n_sequences",
        "n_starts == n_sequences + 1",
        "n_tokens >= n_sequences + max_seq_len - 1",
        "n_tokens <= n_sequences * max_seq_len",
    ),
    inputs={
        "projected_qkvz": _tensor("Contiguous Q, K, V, Z columns.", ("n_tokens", "projection_dim"), _BF16),
        "projected_ba": _tensor("Contiguous B then A columns.", ("n_tokens", "gate_dim"), _BF16),
        "conv_state": _tensor(
            "Live three-token convolution histories.",
            ("n_slots", "conv_dim", 3),
            _BF16,
            mutable=True,
            bound=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "delta_state": _tensor(
            "Live recurrent matrices, value dimension first.",
            ("n_slots", "n_v_heads", "value_dim", "key_dim"),
            _FP32,
            mutable=True,
            # SGLang's own prefill puts a quarter of Q/K/V one BF16 ulp from the
            # reference and rounds again in its chunked recurrence: its state is off by
            # up to 2**-8 of the largest |update x key|, ~2e-2 at N(0, 1) inputs
            bound=ToleranceBound(absolute_tolerance=2e-2, relative_tolerance=1e-2),
        ),
        "cache_indices": _tensor(
            "Distinct state slots for the sequences.",
            ("n_sequences",),
            _INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
        ),
        "cu_seqlens": _tensor(
            "Cumulative sequence boundaries.",
            ("n_starts",),
            _INT32,
            distribution=BoundedCuSeqlensDistribution(total="n_tokens", max_seqlen="max_seq_len"),
        ),
        "has_initial_state": _tensor(
            "Use each slot's initial state, or start from zero.",
            ("n_sequences",),
            DTypeSpec(any_of=(DType.BOOL,)),
        ),
        "conv_weight": _tensor("Four causal convolution taps.", ("conv_dim", 4), _BF16),
        "conv_bias": _tensor("Convolution bias.", ("conv_dim",), _BF16),
        "a_log": _tensor("Log decay magnitude.", ("n_v_heads",), _FP32),
        "dt_bias": _tensor("Gate bias.", ("n_v_heads",), _BF16),
        "norm_weight": _tensor("Gated RMSNorm weights.", ("value_dim",), _BF16),
        "scale": ScalarSpec(
            description="Query scale.",
            dtype=DType.FLOAT32,
            interval=(0.0883883461356163, 128**-0.5),
            default=128**-0.5,
        ),
        "eps": ScalarSpec(
            description="Gated RMSNorm epsilon.",
            dtype=DType.FLOAT32,
            interval=(9.999999974752427e-7, 1e-6),
            default=1e-6,
        ),
    },
    outputs={
        "normalized": TensorSpec(
            description="Gated normalized BF16 values.",
            shape=("n_tokens", "n_v_heads", "value_dim"),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=0.005, relative_tolerance=0.02 + 2**-7),
        ),
        "values": TensorSpec(
            description="Grouped E4M3FN values.",
            shape=("n_tokens", "value_width"),
            dtype=_FP8,
            error_bounds=ToleranceBound(absolute_tolerance=2, relative_tolerance=0.125 + 2**-3),
        ),
        "scales": TensorSpec(
            description="One FP32 scale per token and value head.",
            shape=("n_tokens", "n_v_heads"),
            dtype=_FP32,
            error_bounds=ToleranceBound(absolute_tolerance=1e-7, relative_tolerance=0.02),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnPrefillGroupFp8QuantReference(),
    baseline=GdnPrefillGroupFp8QuantBaseline(),
)

# The same prefill where out_proj takes BF16 (Qwen3.5's MXFP4 checkpoint keeps its GDN layers
# unquantized): the gated normalized output alone.
GDN_PREFILL = OpContract(
    contract_id="gdn_prefill@1.0",
    op_type="qwen3_5",
    description=(
        "Qwen3.5 GDN prefill from contiguous Q/K/V/Z and B/A projections. Each sequence "
        "uses its distinct cache_indices slot; fresh sequences ignore the slot's old values. "
        "Causal width-four SiLU convolution updates conv_state, Q and K are L2-normalized "
        "and rounded to BF16, and the gated delta recurrence updates FP32 delta_state "
        "in [value,key] order. BF16 attention output is gated RMS-normalized and rounded to "
        "BF16. Only the indexed state slots change. cu_seqlens partitions all tokens into "
        "positive sequences with actual maximum max_seq_len. Unindexed state slots and all "
        "other inputs are preserved."
    ),
    axes=GDN_PREFILL_GROUP_FP8_QUANT.axes,
    attrs=GDN_PREFILL_GROUP_FP8_QUANT.attrs,
    constraints=GDN_PREFILL_GROUP_FP8_QUANT.constraints,
    inputs=GDN_PREFILL_GROUP_FP8_QUANT.inputs,
    outputs={"normalized": GDN_PREFILL_GROUP_FP8_QUANT.outputs["normalized"]},
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnPrefillReference(),
    baseline=GdnPrefillBaseline(),
)

# Qwen3.8's prefill: up to 48 value heads, three a key head, on a BF16 checkpoint, the output gate
# a sigmoid; out_proj (Quark per-token FP8) quantizes the BF16 rows itself.
# SGLang's own prefill computes its chunks' products from BF16 operands: over thousands of tokens
# single elements end far from the FP32 recurrence (0.1 to 0.2 in an output of unit size) while the
# tensors stay close, so both bounds are on the whole tensor. At N(0, 1) inputs sglang's output is
# at 47 dB and the states it writes at 46 dB, from 2048 to 16384 tokens; slots a call leaves alone
# only raise the pool's figure.
_SIGMOID_GATE_SNR = SqnrBound(min_sqnr_db=45.0)
GDN_PREFILL_SIGMOID_GATE = OpContract(
    contract_id="gdn_prefill_sigmoid_gate@1.0",
    op_type="qwen3_5",
    description=(
        "Qwen3.8 GDN prefill from contiguous Q/K/V/Z and B/A projections. Each sequence "
        "uses its distinct cache_indices slot; fresh sequences ignore the slot's old values. "
        "Causal width-four SiLU convolution updates conv_state, Q and K are L2-normalized "
        "and rounded to BF16, and the gated delta recurrence updates BF16 delta_state "
        "in [value,key] order, carried in FP32 over a sequence. BF16 attention output is "
        "RMS-normalized, gated by the sigmoid of Z and rounded to BF16. Only the indexed state "
        "slots change. cu_seqlens partitions all tokens into positive sequences with actual "
        "maximum max_seq_len. Unindexed state slots and all other inputs are preserved."
    ),
    axes={
        **GDN_PREFILL_GROUP_FP8_QUANT.axes,
        "n_v_heads": axis("Value heads on this rank.", 1, 48),
        "conv_dim": axis("Convolution channels.", 160, 10240),
    },
    attrs=GDN_PREFILL_GROUP_FP8_QUANT.attrs,
    constraints=tuple(
        "n_k_heads <= 16" if c == "n_k_heads <= 4" else c for c in GDN_PREFILL_GROUP_FP8_QUANT.constraints
    ),
    inputs={
        **GDN_PREFILL_GROUP_FP8_QUANT.inputs,
        "delta_state": _tensor(
            "Live recurrent matrices, value dimension first.",
            ("n_slots", "n_v_heads", "value_dim", "key_dim"),
            _BF16,
            mutable=True,
            bound=_SIGMOID_GATE_SNR,
        ),
    },
    outputs={
        "normalized": TensorSpec(
            description="Gated normalized BF16 values.",
            shape=("n_tokens", "n_v_heads", "value_dim"),
            dtype=_BF16,
            error_bounds=_SIGMOID_GATE_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnPrefillSigmoidGateReference(),
    baseline=GdnPrefillSigmoidGateBaseline(),
)

# Decode reads the same projections, weights and state pools as prefill, one token a row.
_PREFILL = GDN_PREFILL_GROUP_FP8_QUANT
_DECODE_AXES = {
    "n_tokens": axis("Decode rows: one token each, padding rows included.", 1, 2048, is_var=True),
    **{
        n: _PREFILL.axes[n]
        for n in (
            "n_slots",
            "n_v_heads",
            "key_dim",
            "value_dim",
            "conv_dim",
            "value_width",
            "n_k_heads",
            "projection_dim",
            "gate_dim",
        )
    },
}
_DECODE_CONSTRAINTS = (
    "conv_dim > value_width",
    "(conv_dim - value_width) % (2 * key_dim) == 0",
    "n_k_heads >= 1",
    "n_k_heads <= 4",
    "n_v_heads % n_k_heads == 0",
    # drawn indices are distinct, -1 among them at most once
    "n_tokens <= n_slots + 1",
)
_DECODE_INPUTS = {
    **{n: _PREFILL.inputs[n] for n in ("projected_qkvz", "projected_ba", "conv_state")},
    "delta_state": _tensor(
        "Live recurrent matrices, value dimension first.",
        ("n_slots", "n_v_heads", "value_dim", "key_dim"),
        _FP32,
        mutable=True,
        # one step's change is |update x key|; a Q/K/V channel a correct kernel
        # rounds to the neighbouring BF16 value moves it by 2**-8 of that
        bound=ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=1e-2),
    ),
    "cache_indices": _tensor(
        "Each row's distinct state slot, or -1 for a padding row.",
        ("n_tokens",),
        _INT32,
        distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1", distinct=True),
    ),
    **{n: _PREFILL.inputs[n] for n in ("conv_weight", "a_log", "dt_bias", "norm_weight", "scale", "eps")},
}
_DECODE_TEXT = (
    "Qwen3.5 GDN decode, one token per row, from contiguous Q/K/V/Z and B/A "
    "projections. A row whose cache index is -1 is padding: it reads and changes no "
    "state, and its core output is zero. Every other row uses its distinct slot: the "
    "causal width-four convolution of the slot's three-token history and the row's "
    "Q/K/V channels rounds each tap's product to BF16 and sums the four in FP32, "
    "oldest first; its SiLU is rounded to BF16, and the history shifts the row in. "
    "Q and K are L2-normalized in FP32 and Q is multiplied by scale; the gated delta "
    "rule with BF16 beta updates the slot's FP32 delta_state in [value,key] order, "
    "and the core output is rounded to BF16. The core is gated RMS-normalized with "
    "norm_weight and SiLU of the row's Z, then rounded to BF16"
)

GDN_DECODE_GROUP_FP8_QUANT = OpContract(
    contract_id="gdn_decode_group_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        f"{_DECODE_TEXT} and quantized per value head to E4M3FN, with "
        "scale=max(amax,1e-10)/448. Unindexed state slots and all other inputs are "
        "preserved."
    ),
    axes=_DECODE_AXES,
    constraints=_DECODE_CONSTRAINTS,
    inputs=_DECODE_INPUTS,
    outputs={n: _PREFILL.outputs[n] for n in ("values", "scales")},
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnDecodeGroupFp8QuantReference(),
    baseline=GdnDecodeGroupFp8QuantBaseline(),
)

GDN_DECODE = OpContract(
    contract_id="gdn_decode@1.0",
    op_type="qwen3_5",
    description=(f"{_DECODE_TEXT}. Unindexed state slots and all other inputs are preserved."),
    axes=_DECODE_AXES,
    constraints=_DECODE_CONSTRAINTS,
    inputs=_DECODE_INPUTS,
    outputs={"normalized": _PREFILL.outputs["normalized"]},
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnDecodeReference(),
    baseline=GdnDecodeBaseline(),
)

# How a call hands its input projections: row-major, or as sglang's BF16 input projection hands them
# up to 64 rows, column slices of one packed GEMM's output, whose rows lie a packed row apart.
_PROJECTION_LAYOUTS = LayoutVariantsSpec(
    by_name={
        "row_major": LayoutVariant(
            detect_facts=(LayoutFact(location="arg", name="projection_storage", expected_value="row_major"),)
        ),
        "strided_rows": LayoutVariant(
            layouts={"projected_qkvz": StridedRows(), "projected_ba": StridedRows()},
            detect_facts=(
                LayoutFact(location="arg", name="projection_storage", expected_value="strided_rows"),
            ),
        ),
    }
)

# The same decode on the projections as sglang hands them, the packed GEMM's column slices too: the op
# above takes contiguous copies of those, two launches a layer. Its heads go up to an unsharded
# Qwen3.5-35B-A3B's (an RL rollout engine at TP1): 16 key heads, 32 value heads.
GDN_DECODE_SLICED = OpContract(
    contract_id="gdn_decode_sliced@1.0",
    op_type="qwen3_5",
    description=(
        f"{_DECODE_TEXT}. The rows of projected_qkvz and of projected_ba may lie apart. Unindexed "
        "state slots and all other inputs are preserved."
    ),
    axes={
        **_DECODE_AXES,
        "n_v_heads": axis("Value heads on this rank.", 1, 32),
        "conv_dim": axis("Convolution channels.", 160, 8192),
    },
    constraints=tuple("n_k_heads <= 16" if c == "n_k_heads <= 4" else c for c in _DECODE_CONSTRAINTS),
    inputs=_DECODE_INPUTS,
    outputs={"normalized": _PREFILL.outputs["normalized"]},
    layout_variants=_PROJECTION_LAYOUTS,
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnDecodeReference(),
    baseline=GdnDecodeSlicedBaseline(),
)

# Speculative verify of a draft chain: draft_tokens rows per request, the recurrence's state after
# each draft token kept for sglang's commit, which scatters the accepted step's back after the call.
_VERIFY_AXES = {
    "n_sequences": axis("Verified requests, padding requests included.", 1, 256, is_var=True),
    "n_tokens": axis("Draft tokens of all requests, request by request.", 1, 2048, is_var=True),
    "n_inter_rows": axis(
        "Rows of the per-request intermediate buffers.", 1, 2048, is_var=True, any_size=True
    ),
    "inter_steps": axis("Steps each intermediate state row holds.", 1, 16, is_var=True, any_size=True),
    "n_slots": _PREFILL.axes["n_slots"],
    "n_v_heads": axis("Value heads on this rank.", 1, 32),
    "key_dim": _PREFILL.axes["key_dim"],
    "value_dim": _PREFILL.axes["value_dim"],
    "conv_dim": axis("Convolution channels.", 160, 6144),
    **{n: _PREFILL.axes[n] for n in ("value_width", "n_k_heads", "projection_dim", "gate_dim")},
}
_VERIFY_CONSTRAINTS = (
    "conv_dim > value_width",
    "(conv_dim - value_width) % (2 * key_dim) == 0",
    "n_k_heads >= 1",
    "n_k_heads <= 8",
    "n_v_heads % n_k_heads == 0",
    "n_tokens == draft_tokens * n_sequences",
    "inter_steps >= draft_tokens",
    "n_inter_rows >= n_sequences",
    "n_sequences <= n_slots",
)
# the state pools hold BF16 (sglang's SGLANG_MAMBA_SSM_DTYPE) or FP32; the intermediate states the same
_STATE = DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32))
_VERIFY_INPUTS = {
    **{n: _PREFILL.inputs[n] for n in ("projected_qkvz", "projected_ba", "conv_state")},
    "delta_state": _tensor(
        "Recurrent matrices before the draft tokens, value dimension first.",
        ("n_slots", "n_v_heads", "value_dim", "key_dim"),
        _STATE,
    ),
    "cache_indices": _tensor(
        "Each request's distinct state slot, or -1 for a padding request.",
        ("n_sequences",),
        _INT32,
        # drawn live: sglang's own chain, the baseline, sizes its padding requests (CUDA graph
        # padding) by query_start_loc, which the ops do not take
        distribution=IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
    ),
    "inter_indices": _tensor(
        "Each request's distinct row of the intermediate buffers.",
        ("n_sequences",),
        _INT32,
        distribution=IntRangeDistribution(lo=0, hi="n_inter_rows - 1", distinct=True),
    ),
    "inter_ssm": _tensor(
        "Recurrent matrix after each draft token, value dimension first.",
        ("n_inter_rows", "inter_steps", "n_v_heads", "value_dim", "key_dim"),
        DTypeSpec(same_as_tensor="delta_state"),
        mutable=True,
        # as decode's state: a Q/K/V channel one BF16 ulp away moves a step by 2**-8 of it
        bound=ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=1e-2),
    ),
    "inter_conv": _tensor(
        "Convolution inputs from the history's second token through the last draft token.",
        ("n_inter_rows", "conv_dim", 6),
        _BF16,
        mutable=True,
        bound=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
    **{n: _PREFILL.inputs[n] for n in ("conv_weight", "a_log", "dt_bias", "norm_weight", "scale", "eps")},
}
_VERIFY_ATTRS = {
    "draft_tokens": attr("Draft tokens per request.", 4, default=4, param_name="draft_tokens"),
}
_VERIFY_TEXT = (
    "Qwen3.5 GDN speculative verify of draft chains: draft_tokens rows per request, request by request, "
    "from Q/K/V/Z and B/A projections whose rows may lie apart. A request whose cache index is -1 is "
    "padding: it reads and changes no state or buffer row, and its core output is zero. Every other "
    "request uses its distinct slot and its distinct inter_indices row r. Its convolution window is "
    "the slot's three-token history followed by its rows' Q/K/V channels; draft token t convolves "
    "window positions t..t+3 with width four, each tap's product rounded to BF16 and the four summed "
    "in FP32, oldest first, and its SiLU is rounded to BF16. inter_conv[r] becomes window positions "
    "1..6, and conv_state's slot the last three draft tokens' channels. Q and K are L2-normalized in "
    "FP32 and Q multiplied by scale. Starting from the slot's delta_state in FP32, which does not "
    "change, each draft token applies the gated delta rule with FP32 beta=sigmoid(b) and decay "
    "exp(-exp(a_log) softplus(a + dt_bias)) in [value,key] order, keeping the state in FP32 across "
    "the chain; inter_ssm[r, t] is the state after token t in inter_ssm's dtype, and the core output "
    "is rounded to BF16. Other inter_ssm steps and rows are left alone. The core is gated "
    "RMS-normalized with norm_weight and SiLU of the row's Z, then rounded to BF16"
)

GDN_VERIFY_GROUP_FP8_QUANT = OpContract(
    contract_id="gdn_verify_group_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        f"{_VERIFY_TEXT} and quantized per value head to E4M3FN, with scale=max(amax,1e-10)/448. "
        "Unindexed state slots and all other inputs are preserved."
    ),
    axes=_VERIFY_AXES,
    attrs=_VERIFY_ATTRS,
    constraints=_VERIFY_CONSTRAINTS,
    inputs=_VERIFY_INPUTS,
    outputs={n: _PREFILL.outputs[n] for n in ("values", "scales")},
    layout_variants=_PROJECTION_LAYOUTS,
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnVerifyGroupFp8QuantReference(),
    baseline=GdnVerifyGroupFp8QuantBaseline(),
)

GDN_VERIFY_TOKEN_FP8_QUANT = OpContract(
    contract_id="gdn_verify_token_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        f"{_VERIFY_TEXT} and quantized per row to E4M3FN over all its value heads, with "
        "scale=max(amax,1e-10)/448, the values multiplied by 1/scale. Unindexed state slots and all "
        "other inputs are preserved."
    ),
    axes=_VERIFY_AXES,
    attrs=_VERIFY_ATTRS,
    constraints=_VERIFY_CONSTRAINTS,
    inputs=_VERIFY_INPUTS,
    outputs={
        "values": TensorSpec(
            description="Per-row E4M3FN values.",
            shape=("n_tokens", "value_width"),
            dtype=_FP8,
            error_bounds=_PREFILL.outputs["values"].error_bounds,
        ),
        "scales": TensorSpec(
            description="One FP32 scale per row.",
            shape=("n_tokens", 1),
            dtype=_FP32,
            error_bounds=_PREFILL.outputs["scales"].error_bounds,
        ),
    },
    layout_variants=_PROJECTION_LAYOUTS,
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnVerifyTokenFp8QuantReference(),
    baseline=GdnVerifyTokenFp8QuantBaseline(),
)

GDN_VERIFY = OpContract(
    contract_id="gdn_verify@1.0",
    op_type="qwen3_5",
    description=f"{_VERIFY_TEXT}. Unindexed state slots and all other inputs are preserved.",
    axes=_VERIFY_AXES,
    attrs=_VERIFY_ATTRS,
    constraints=_VERIFY_CONSTRAINTS,
    inputs=_VERIFY_INPUTS,
    outputs={"normalized": _PREFILL.outputs["normalized"]},
    layout_variants=_PROJECTION_LAYOUTS,
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnVerifyReference(),
    baseline=GdnVerifyBaseline(),
)
# Speculative verify under sglang's ReplaySSM spec ring (--enable-linear-replayssm-spec, a BF16
# checkpoint; Qwen3.8 / qwen4_exp, sigmoid output gate): the checkpoint stays as it is, and each
# draft token's compact record (its update, normalized key and log decay) goes to the request's
# circular ring, which sglang's commit folds into the checkpoint after acceptance.
_REPLAY_AXES = {
    "n_sequences": axis("Verified requests, padding requests included.", 1, 256, is_var=True),
    "n_tokens": axis("Draft tokens of all requests, request by request.", 1, 1024, is_var=True),
    "n_slots": axis("Allocated checkpoint slots.", 1, 4096, is_var=True, any_size=True),
    "n_replay_rows": axis("Rows of the per-request rings and cursors.", 1, 1024, is_var=True, any_size=True),
    "n_inter_rows": axis("Rows of the per-request conv windows.", 1, 1024, is_var=True, any_size=True),
    "ring_len": axis("Ring positions per request (a power of two).", 8, 64),
    "n_v_heads": axis("Value heads on this rank.", 1, 64),
    "key_dim": axis("Key head width.", 128, 128),
    "value_dim": axis("FP8 group and value-head width.", 128, 128),
    "conv_dim": axis("Convolution channels.", 384, 12288),
    "value_width": derived_axis("Total value width.", "n_v_heads * value_dim"),
    "n_k_heads": derived_axis("Key heads on this rank.", "(conv_dim - value_width) // (2 * key_dim)"),
    "projection_dim": derived_axis("Q/K/V/Z projection width.", "conv_dim + value_width"),
    "gate_dim": derived_axis("B/A projection width.", "2 * n_v_heads"),
}
_REPLAY_CONSTRAINTS = (
    "conv_dim > value_width",
    "(conv_dim - value_width) % (2 * key_dim) == 0",
    "n_k_heads >= 1",
    "n_v_heads % n_k_heads == 0",
    "n_tokens == draft_tokens * n_sequences",
    "ring_len >= 2 * draft_tokens",
    # a power of two: sglang's launcher asserts it, and positions wrap by masking with ring_len - 1
    "bit_length(ring_len - 1) < bit_length(ring_len)",
    "n_replay_rows >= n_sequences",
    "n_inter_rows >= n_sequences",
    "n_sequences <= n_slots",
)
# The ring keeps each FP32 record as a BF16 high part and the BF16 rest (sglang's commit sums them).
# Kernel and reference sum in different orders, so a value near a BF16 rounding boundary may round its
# high part one ulp apart (2**-8 of it, within the relative bound) and its low part by that ulp:
# at the drawn magnitudes (|update| up to ~16, |key| <= 1) at most 2**-4 and 2**-8. An update also
# carries its value channel, SiLU's output rounded to BF16: where that rounding falls on a boundary,
# two correct kernels' channels are one BF16 ulp apart (up to 2**-5 below 8), and so is that one
# element of the update, however small the element itself came out; the absolute part of the high
# bound allows that step. These bounds alone would pass a low part of zeros: the reference's check
# also compares each record's high + low sum.
_RING_D_HIGH = ToleranceBound(absolute_tolerance=2**-5, relative_tolerance=2**-7)
_RING_D_LOW = ToleranceBound(absolute_tolerance=2**-3, relative_tolerance=0)
_RING_K_HIGH = ToleranceBound(absolute_tolerance=1e-4, relative_tolerance=2**-7)
_RING_K_LOW = ToleranceBound(absolute_tolerance=2**-6, relative_tolerance=0)
_REPLAY_INPUTS = {
    **{n: _PREFILL.inputs[n] for n in ("projected_qkvz", "projected_ba", "conv_state")},
    "delta_state": _tensor(
        "Checkpoints before the window, value dimension first; read only.",
        ("n_slots", "n_v_heads", "value_dim", "key_dim"),
        _BF16,
    ),
    "cache_indices": _tensor(
        "Each request's distinct checkpoint slot, or -1 for a padding request.",
        ("n_sequences",),
        _INT32,
        # drawn distinct, -1 among them at most once: sglang's replay chain, the baseline, takes a
        # padding request by its -1 (the conv update's pad slot, the replay kernel's null block)
        distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1", distinct=True),
    ),
    "replay_indices": _tensor(
        "Each request's distinct ring and cursor row (its request slot).",
        ("n_sequences",),
        DTypeSpec(any_of=(DType.INT32, DType.INT64)),
        distribution=IntRangeDistribution(lo=0, hi="n_replay_rows - 1", distinct=True),
    ),
    "inter_indices": _tensor(
        "Each request's distinct conv window row.",
        ("n_sequences",),
        _INT32,
        distribution=IntRangeDistribution(lo=0, hi="n_inter_rows - 1", distinct=True),
    ),
    "inter_conv": _tensor(
        "Convolution inputs from the history's second token through the last draft token.",
        ("n_inter_rows", "conv_dim", 6),
        _BF16,
        mutable=True,
        bound=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
    "ring_d": _tensor(
        "Ring update vectors, high BF16 part.",
        ("n_replay_rows", "n_v_heads", "ring_len", "value_dim"),
        _BF16,
        mutable=True,
        bound=_RING_D_HIGH,
    ),
    "ring_d_lo": _tensor(
        "Ring update vectors, low BF16 part.",
        ("n_replay_rows", "n_v_heads", "ring_len", "value_dim"),
        _BF16,
        mutable=True,
        bound=_RING_D_LOW,
    ),
    "ring_k": _tensor(
        "Ring normalized keys, high BF16 part.",
        ("n_replay_rows", "n_k_heads", "ring_len", "key_dim"),
        _BF16,
        mutable=True,
        bound=_RING_K_HIGH,
    ),
    "ring_k_lo": _tensor(
        "Ring normalized keys, low BF16 part.",
        ("n_replay_rows", "n_k_heads", "ring_len", "key_dim"),
        _BF16,
        mutable=True,
        bound=_RING_K_LOW,
    ),
    "ring_g": _tensor(
        "Ring log decays.",
        ("n_replay_rows", "n_v_heads", "ring_len"),
        _FP32,
        mutable=True,
        bound=ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-5),
    ),
    "write_pos": _tensor(
        "Committed ring records per row: 0, as sglang's commit folds the ring into a BF16 checkpoint "
        "after every verify.",
        ("n_replay_rows",),
        _INT32,
        distribution=IntRangeDistribution(lo=0, hi=0),
    ),
    "cache_base": _tensor(
        "Ring position of each row's oldest committed record.",
        ("n_replay_rows",),
        _INT32,
        distribution=IntRangeDistribution(lo=0, hi="ring_len - 1"),
    ),
    **{n: _PREFILL.inputs[n] for n in ("conv_weight", "a_log", "dt_bias", "norm_weight", "scale", "eps")},
}

GDN_REPLAY_VERIFY_TOKEN_FP8_QUANT = OpContract(
    contract_id="gdn_replay_verify_token_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        "GDN speculative verify of draft chains against sglang's ReplaySSM spec ring "
        "(Qwen3.8, sigmoid output gate): draft_tokens rows per request, request by request, from "
        "Q/K/V/Z and B/A projections whose rows may lie apart. A request whose cache index is -1 "
        "is padding: it reads and changes no state, window or ring row, and its values are zero. "
        "Every other request uses its distinct slot, its distinct replay_indices row r and its "
        "distinct inter_indices row. Its convolution window is the slot's three-token history "
        "followed by its rows' Q/K/V channels; draft token t convolves window positions t..t+3 "
        "with width four, each tap's product rounded to BF16 and the four summed in FP32, oldest "
        "first, and its SiLU is rounded to BF16. inter_conv's row becomes window positions 1..6, "
        "and conv_state's slot the last three draft tokens' channels. Q and K are L2-normalized "
        "(1/sqrt(sum+1e-6)) in FP32 and Q multiplied by scale. The FP32 state starts from the "
        "slot's delta_state (unchanged), advanced over ring row r's write_pos committed records "
        "from position cache_base (state = exp(g) state + d k^T, d and k high plus low parts, "
        "positions mod ring_len). Each draft token applies the gated delta rule with FP32 "
        "beta=sigmoid(b) and g = -exp(a_log) softplus(a + dt_bias) in [value,key] order; while "
        "write_pos + t < ring_len its update u = beta (v - exp(g) h k), its normalized key and g "
        "go to ring position (cache_base + write_pos + t) mod ring_len, u and k as a BF16 high "
        "part and the BF16 rest; other ring positions and rows are left alone. The core output "
        "is rounded to BF16, gated RMS-normalized with norm_weight and sigmoid of the row's Z, "
        "rounded to BF16 and quantized per row to E4M3FN over all its value heads, with "
        "scale=max(amax,1e-10)/448, the values multiplied by 1/scale. Unindexed slots and rows "
        "and all other inputs are preserved."
    ),
    axes=_REPLAY_AXES,
    attrs=_VERIFY_ATTRS,
    constraints=_REPLAY_CONSTRAINTS,
    inputs=_REPLAY_INPUTS,
    outputs=GDN_VERIFY_TOKEN_FP8_QUANT.outputs,
    layout_variants=_PROJECTION_LAYOUTS,
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnReplayVerifyTokenFp8QuantReference(),
    baseline=GdnReplayVerifyTokenFp8QuantBaseline(),
)
# After a verify step sglang advances each request's ring cursors by its accepted tokens and folds the ring's
# history into the request's BF16 checkpoint for all GDN layers at once (commit_gdn_replayssm_circular): a flush row
# folds write_pos records; a row with a mamba track slot snapshots the state at its accepted step there.
# The kernel walks the records in FP32 in its own order. Drawn log decays are N(0, 1), so a state may grow by
# exp(16) over a ring and cancel to a small value, where its FP32 rounding is large next to that value: a few
# elements in a billion; an SQNR bound against the FP64 walk.
_STATE_FOLD = SqnrBound(min_sqnr_db=40.0)
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
GDN_REPLAY_COMMIT = OpContract(
    contract_id="gdn_replay_commit@1.0",
    op_type="qwen3_5",
    description=(
        "Fold of sglang's ReplaySSM spec ring into the BF16 checkpoints of all GDN layers after a verify step, its "
        "cursors already advanced (the cursor reset after the fold is sglang's). A request whose state index is -1 "
        "is padding and changes nothing. For request i with ring row r, n = write_pos[r] and record t at ring "
        "position (cache_base[r] + t) mod ring_len (t < ring_len): log decay g_t, update d_t = ring_d + ring_d_lo "
        "and key k_t = ring_k + ring_k_lo (key head h // (n_v_heads / n_k_heads)), summed in FP32. S_j is the FP32 "
        "[value,key] state after j records from the checkpoint S_0 at state_indices[i]: S_j = exp(g) S_(j-1) + d "
        "k^T. Where is_flush[r] != 0 the checkpoint becomes S_min(n, ring_len) rounded to BF16. Where "
        "track_steps[i] >= 0 and track_indices[i] >= 0, the checkpoint slot track_indices[i] becomes S_j rounded "
        "to BF16 with j = n - accept_lens[i] + track_steps[i] + 1 clamped to [0, ring_len], from the checkpoint "
        "before the fold. folded[i] is the records request i folded: min(n, ring_len) where it folds, else 0. "
        "Every other slot and input is preserved."
    ),
    axes={
        "n_layers": axis("GDN layers.", 1, 128),
        "n_sequences": axis("Committed requests, padding included.", 1, 1024, is_var=True, any_size=True),
        "n_slots": axis("Checkpoint slots: state and track slots.", 2, 8192, is_var=True, any_size=True),
        "n_replay_rows": axis("Rows of the rings and cursors.", 1, 2048, is_var=True, any_size=True),
        "ring_len": axis("Ring positions per request (a power of two).", 8, 64),
        "n_v_heads": axis("Value heads on this rank.", 1, 64),
        "n_k_heads": axis("Key heads on this rank.", 1, 64),
        "key_dim": axis("Key head width.", 128, 128),
        "value_dim": axis("Value head width.", 128, 128),
    },
    constraints=(
        "n_v_heads % n_k_heads == 0",
        "bit_length(ring_len - 1) < bit_length(ring_len)",
        "n_slots >= 2 * n_sequences + 2",
        "n_replay_rows >= n_sequences",
    ),
    inputs={
        "checkpoint": _tensor(
            "BF16 checkpoints of all GDN layers, value dimension first.",
            ("n_layers", "n_slots", "n_v_heads", "value_dim", "key_dim"),
            _BF16,
            mutable=True,
            bound=_STATE_FOLD,
        ),
        "ring_d": _tensor(
            "Ring updates, high BF16 part.",
            ("n_layers", "n_replay_rows", "n_v_heads", "ring_len", "value_dim"),
            _BF16,
        ),
        "ring_d_lo": _tensor(
            "Ring updates, low BF16 part.",
            ("n_layers", "n_replay_rows", "n_v_heads", "ring_len", "value_dim"),
            _BF16,
        ),
        "ring_k": _tensor(
            "Ring keys, high BF16 part.",
            ("n_layers", "n_replay_rows", "n_k_heads", "ring_len", "key_dim"),
            _BF16,
        ),
        "ring_k_lo": _tensor(
            "Ring keys, low BF16 part.",
            ("n_layers", "n_replay_rows", "n_k_heads", "ring_len", "key_dim"),
            _BF16,
        ),
        "ring_g": _tensor("Ring log decays.", ("n_layers", "n_replay_rows", "n_v_heads", "ring_len"), _FP32),
        "state_indices": _tensor(
            "Each request's checkpoint slot, or -1 for padding; drawn in the lower half of the slots.",
            ("n_sequences",),
            DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            distribution=IntRangeDistribution(lo=-1, hi="n_slots // 2 - 1", distinct=True),
        ),
        "replay_indices": _tensor(
            "Each request's ring and cursor row.",
            ("n_sequences",),
            DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            distribution=IntRangeDistribution(lo=0, hi="n_replay_rows - 1", distinct=True),
        ),
        "write_pos": _tensor(
            "Records per row, the accepted tokens added by sglang's cursor advance.",
            ("n_replay_rows",),
            _INT32,
            # sglang folds a BF16 checkpoint at every commit: a ring holds one verify's accepted tokens, at most
            # its draft tokens, and its ring is at least twice as long (ring_len 16 for 4 draft tokens)
            distribution=IntRangeDistribution(lo=0, hi="ring_len // 4"),
        ),
        "cache_base": _tensor(
            "Ring position of each row's oldest record.",
            ("n_replay_rows",),
            _INT32,
            distribution=IntRangeDistribution(lo=0, hi="ring_len - 1"),
        ),
        "is_flush": _tensor(
            "Whether a row folds.",
            ("n_replay_rows",),
            DTypeSpec(any_of=(DType.INT8,)),
            distribution=IntRangeDistribution(lo=0, hi=1),
        ),
        "accept_lens": _tensor(
            "Accepted tokens of each request, its bonus token included.",
            ("n_sequences",),
            _INT32,
            distribution=IntRangeDistribution(lo=1, hi="ring_len // 4"),
        ),
        "track_indices": _tensor(
            "Each request's track slot (its ping-pong buffer), drawn in the upper half of the slots.",
            ("n_sequences",),
            _INT64,
            distribution=IntRangeDistribution(lo="n_slots // 2", hi="n_slots - 1", distinct=True),
        ),
        "track_steps": _tensor(
            "The step of the draft window to snapshot, or -1.",
            ("n_sequences",),
            DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            # sglang's position in the draft window (spec_utils): up to the draft tokens - 1
            distribution=IntRangeDistribution(lo=-1, hi="ring_len // 4 - 1"),
        ),
    },
    outputs={
        "folded": TensorSpec(
            description="Records each request folded into its checkpoint.",
            shape=("n_sequences",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnReplayCommitReference(),
    baseline=GdnReplayCommitBaseline(),
)
# Qwen3.8's (qwen4_exp) GDN prefill in two ops, as a breakable prefill CUDA graph splits the layer:
# the core between the input projections and the gated norm, which reads the batch's live sequences
# and slots and so runs in the graph's eager break, and the sigmoid-gated norm with out_proj's
# per-token FP8 quantization, whose shapes are the graph bucket's alone, inside a captured segment.
_CORE_AXES = {
    "n_tokens": axis("Tokens in this prefill.", 1, 16384, is_var=True, any_size=True),
    "n_sequences": axis("Sequences, each with its own state slot.", 1, 2047, is_var=True, any_size=True),
    "n_slots": axis("Allocated state slots.", 1, 4096, is_var=True, any_size=True),
    "n_v_heads": axis("Value heads on this rank.", 1, 64),
    "key_dim": axis("Key head width.", 128, 128),
    "value_dim": axis("Value head width.", 128, 128),
    "conv_dim": axis("Convolution channels.", 384, 12288),
    "value_width": derived_axis("Total value width.", "n_v_heads * value_dim"),
    "n_k_heads": derived_axis("Key heads on this rank.", "(conv_dim - value_width) // (2 * key_dim)"),
    "projection_dim": derived_axis("Q/K/V/Z projection width.", "conv_dim + value_width"),
    "gate_dim": derived_axis("B/A projection width.", "2 * n_v_heads"),
    "n_starts": axis("Sequence boundaries.", 2, 2048, is_var=True, any_size=True),
}
_CORE_CONSTRAINTS = (
    "n_starts == n_sequences + 1",
    "conv_dim > value_width",
    "(conv_dim - value_width) % (2 * key_dim) == 0",
    "n_k_heads >= 1",
    "n_v_heads % n_k_heads == 0",
    "n_sequences <= n_tokens",
    "n_sequences <= n_slots",
)
# a BF16 state rounds every chunk's states and the store; the FP32 snapshot is the walk's own state
_STATE_BOUND = ToleranceBound(absolute_tolerance=2e-2, relative_tolerance=1e-2)
_CORE_INPUTS = {
    "projected_qkvz": _tensor(
        "Contiguous Q, K, V, Z columns; Z is not read.", ("n_tokens", "projection_dim"), _BF16
    ),
    "projected_ba": _tensor("Contiguous B then A columns.", ("n_tokens", "gate_dim"), _BF16),
    "conv_state": _PREFILL.inputs["conv_state"],
    "delta_state": _tensor(
        "Live recurrent matrices, value dimension first.",
        ("n_slots", "n_v_heads", "value_dim", "key_dim"),
        _STATE,
        mutable=True,
        bound=_STATE_BOUND,
    ),
    "cache_indices": _PREFILL.inputs["cache_indices"],
    "cu_seqlens": _tensor(
        "Cumulative sequence boundaries.",
        ("n_starts",),
        _INT32,
        distribution=CuSeqlensDistribution(min_seqlen=1, total="n_tokens"),
    ),
    "has_initial_state": _PREFILL.inputs["has_initial_state"],
    "track_chunk_idx": _tensor(
        "Per sequence, the chunk before which its state is snapshotted, or -1.",
        ("n_sequences",),
        _INT32,
        distribution=IntRangeDistribution(lo=-1, hi="n_tokens // 64"),
    ),
    "track_state": _tensor(
        "Per-sequence FP32 state snapshots, value dimension first.",
        ("n_sequences", "n_v_heads", "value_dim", "key_dim"),
        _FP32,
        mutable=True,
        bound=_STATE_BOUND,
    ),
    "conv_weight": _PREFILL.inputs["conv_weight"],
    "a_log": _PREFILL.inputs["a_log"],
    "dt_bias": _PREFILL.inputs["dt_bias"],
    "scale": _PREFILL.inputs["scale"],
}

GDN_PREFILL_CORE = OpContract(
    contract_id="gdn_prefill_core@1.0",
    op_type="qwen3_5",
    description=(
        "Qwen3.8 GDN prefill core, from the contiguous Q/K/V/Z and B/A projections to the BF16 "
        "attention output before the gated norm. cu_seqlens partitions all tokens into positive "
        "sequences; each uses its distinct cache_indices slot, read only where has_initial_state "
        "(a fresh sequence starts from a zero convolution history and a zero state). The causal "
        "width-four SiLU convolution of the Q/K/V columns (history first, FP32 sums) is rounded to "
        "BF16; Q and K are L2-normalized (1/sqrt(sum+1e-6)) and rounded to BF16. Each token applies "
        "the gated delta rule with beta=sigmoid(b) rounded to BF16 and g = -exp(a_log) "
        "softplus(a + dt_bias) to the FP32 [value,key] state; the output scale (q S^T) is rounded "
        "to BF16. The slot's conv_state becomes the sequence's last three convolution inputs "
        "(older history for a shorter sequence) and its delta_state the final state in its dtype. "
        "Where 0 <= track_chunk_idx < the sequence's 64-token chunk count, track_state's row becomes "
        "the FP32 state before that chunk; other rows are left alone. Unindexed slots and all other "
        "inputs are preserved."
    ),
    axes=_CORE_AXES,
    constraints=_CORE_CONSTRAINTS,
    inputs=_CORE_INPUTS,
    outputs={
        "core": TensorSpec(
            description="BF16 attention output, before the gated norm.",
            shape=("n_tokens", "n_v_heads", "value_dim"),
            dtype=_BF16,
            # sglang's chain is ~43-48 dB from the FP32 recurrence at N(0, 1) projections
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnPrefillCoreReference(),
    baseline=GdnPrefillCoreBaseline(),
)

GDN_SIGMOID_NORM_TOKEN_FP8_QUANT = OpContract(
    contract_id="gdn_sigmoid_norm_token_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        "Qwen3.8 GDN output gate and out_proj's per-token FP8 input: each value head of a core row "
        "is RMS-normalized in FP32 (mean square plus eps), multiplied by norm_weight and by "
        "sigmoid of the row's gate (the Z columns of the packed projection, read in place) and "
        "rounded to BF16; the row is quantized to E4M3FN over all its value heads, with "
        "scale=max(amax,1e-10)/448 and the values divided by it."
    ),
    axes={
        "n_tokens": axis("Rows.", 1, 16384, is_var=True, any_size=True),
        "n_v_heads": axis("Value heads on this rank.", 1, 64),
        "value_dim": axis("Value head width.", 128, 128),
        "value_width": derived_axis("Total value width.", "n_v_heads * value_dim"),
    },
    inputs={
        "core": _tensor("BF16 attention output rows.", ("n_tokens", "n_v_heads", "value_dim"), _BF16),
        "gate": _tensor("The output gate's Z rows.", ("n_tokens", "n_v_heads", "value_dim"), _BF16),
        "norm_weight": _PREFILL.inputs["norm_weight"],
        "eps": _PREFILL.inputs["eps"],
    },
    outputs=GDN_VERIFY_TOKEN_FP8_QUANT.outputs,
    # sglang's gate is the Z columns of the packed Q/K/V/Z projection: rows a projection row apart
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(
                detect_facts=(LayoutFact(location="arg", name="gate_storage", expected_value="row_major"),)
            ),
            "strided_rows": LayoutVariant(
                layouts={"gate": StridedRows()},
                detect_facts=(
                    LayoutFact(location="arg", name="gate_storage", expected_value="strided_rows"),
                ),
            ),
        }
    ),
    compare=CompareSpec(determinism="bitwise"),
    reference=GdnSigmoidNormTokenFp8QuantReference(),
    baseline=GdnSigmoidNormTokenFp8QuantBaseline(),
)
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# The FP8 pools' bytes that the kernels' 32-bit offsets address: larger pools stay on sglang.
_POOL_BYTES = 2**31
# A cache slot a correct kernel writes may round its BF16 key one FP8 step away, and a key element
# of RoPE's 2-4 magnitude may round one BF16 ulp (2**-6) away before its rotation, which moves a
# cancelling rotated element near zero by up to 2**-6 * |cos| (cos and sin draw N(0, 1))
_CACHE_BOUND = ToleranceBound(absolute_tolerance=2**-5, relative_tolerance=0.125 + 2**-3)
_ATTENTION_TEMPLATE = (
    "Qwen3.5 full-attention decode on one rank, between qkv_proj and o_proj, one token "
    "per row. projected_qkv holds each query head's query then its output gate, then "
    "the KV heads' keys, then their values. Q and K are RMS-normalized per head with "
    "weight 1 + norm weight and rounded to BF16; each head's first 64 channels take NeoX "
    "RoPE, rounded to BF16, whose frequency f in [0, 32) reads positions[1] when "
    "f % 3 == 1 and f < 33, positions[2] when f % 3 == 2 and f < 30, else positions[0], "
    "in cos_sin_cache's row of 32 cosines then 32 sines. Each row writes its K and V, "
    "{stored}, at its cache_locations slot of key_cache and value_cache{unless}; rows "
    "sharing a slot leave one of their values there. Query head h then attends, through "
    "KV head h // (n_heads // n_kv_heads), the written slots "
    "kv_indices[kv_indptr[r]:kv_indptr[r + 1]] with scores q . k * scale; the "
    "softmax-weighted sum of their values is rounded to BF16, multiplied by sigmoid of "
    "the gate and rounded to BF16"
)
_ATTENTION_TEXT = _ATTENTION_TEMPLATE.format(stored="cast to E4M3FN", unless="")

GATED_ATTENTION_DECODE_GROUP_FP8_QUANT = OpContract(
    contract_id="gated_attention_decode_group_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        f"{_ATTENTION_TEXT}, then quantized in groups of 128 channels to E4M3FN "
        "with scale=max(amax,1e-10)/448. Unwritten slots and all other inputs are preserved."
    ),
    axes={
        "n_tokens": axis("Decode rows: one token each, padding rows included.", 1, 2048, is_var=True),
        "qkv_dim": axis("qkv_proj's output width on this rank.", 256, 81920),
        "n_kv_heads": axis("KV heads on this rank.", 1, 16),
        "head_dim": axis("Query, key and value head width.", 64, 512, multiple_of=64),
        "n_slots": axis("Rows of the KV pools.", 1, 2**31 - 1, is_var=True, any_size=True),
        "n_positions": axis("Rows of the cos/sin table.", 1, 2**25, is_var=True, any_size=True),
        "n_offsets": axis("Offsets in kv_indptr: n_tokens + 1.", 2, 2049, is_var=True),
        "n_kv_tokens": axis("Entries of kv_indices.", 1, 2**29 - 1, is_var=True, any_size=True),
        "n_heads": derived_axis(
            "Query heads on this rank.", "(qkv_dim - 2 * n_kv_heads * head_dim) // (2 * head_dim)"
        ),
        "n_groups": derived_axis("FP8 groups of 128 channels in a row.", "n_heads * head_dim // 128"),
    },
    constraints=(
        "(qkv_dim - 2 * n_kv_heads * head_dim) % (2 * head_dim) == 0",
        "n_heads >= 1",
        "n_heads % n_kv_heads == 0",
        "(n_heads * head_dim) % 128 == 0",
        "n_offsets == n_tokens + 1",
        # every row attends at least one slot, and each row writes its own slot
        "n_kv_tokens >= n_tokens",
        "n_slots >= n_tokens",
        f"n_slots * n_kv_heads * head_dim < {_POOL_BYTES}",
        "n_positions >= 3",
    ),
    inputs={
        "projected_qkv": _tensor(
            "qkv_proj's output: each query head's query then gate, then keys, then values.",
            ("n_tokens", "qkv_dim"),
            _BF16,
        ),
        "q_norm_weight": _tensor("Query RMSNorm weight, applied as 1 + weight.", ("head_dim",), _BF16),
        "k_norm_weight": _tensor("Key RMSNorm weight, applied as 1 + weight.", ("head_dim",), _BF16),
        "positions": _tensor(
            "Each row's temporal, height and width positions.",
            (3, "n_tokens"),
            _INT64,
            # sglang serves positions up to rows - 3, and its fused mRoPE (the Baseline's) reads
            # 160 floats past a temporal position's row
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 3"),
        ),
        "cos_sin_cache": _tensor(
            "Per position, the 32 rotary cosines then the 32 sines.", ("n_positions", ROTARY_DIM), _FP32
        ),
        "cache_locations": _tensor(
            "Each row's KV pool slot.",
            ("n_tokens",),
            _INT64,
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
        ),
        "key_cache": _tensor(
            "This layer's key pool.",
            ("n_slots", "n_kv_heads", "head_dim"),
            _FP8,
            mutable=True,
            bound=_CACHE_BOUND,
        ),
        "value_cache": _tensor(
            "This layer's value pool.",
            ("n_slots", "n_kv_heads", "head_dim"),
            _FP8,
            mutable=True,
            bound=_CACHE_BOUND,
        ),
        "kv_indptr": _tensor(
            "Where each row's slots start in kv_indices, then where the last row's end.",
            ("n_offsets",),
            _INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_kv_tokens"),
        ),
        "kv_indices": _tensor(
            "The pool slots each row attends, row after row.",
            ("n_kv_tokens",),
            _INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1"),
        ),
        "eps": ScalarSpec(
            description="Q and K RMSNorm epsilon.",
            dtype=DType.FLOAT32,
            interval=(9.999999974752427e-7, 1e-6),
            default=1e-6,
        ),
        "scale": ScalarSpec(
            description="Multiplies every score.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=256**-0.5,
        ),
    },
    # sglang's own decode is lossier than the reference: on an FP8 cache, aiter's
    # paged_attention_ragged rounds Q and each 256-token partition's softmax weights to E4M3
    # (flushing the smallest to zero) and keeps the partitions' outputs in BF16. On the small
    # test Point, CI's unittest-aklr (run 41950785417) found it 6.3x past a per-element bound
    # of 2 + 0.125|y| on 3.1% of the values and 1.9x past 3% on 25% of the scales; an FP64
    # emulation of those roundings, which gives the same numbers there, comes to 25.7-27.6 dB
    # (values) and 31.7-32.5 dB (scales) on it, 21.8-23.1 dB and 26.7-34.1 dB at the schemas'
    # Points, with scales up to 30% off. The bounds sit some 6-7 dB under that, twice sglang's
    # error; kernels wrong on purpose (no gate, sequential mRoPE sections, no Q norm, a
    # 128**-0.5 scale, 240 for E4M3FNUZ) stay under 9 dB (values) and 10 dB (scales) at those
    # Points, at most 16.4 and 16.8 dB on the small one. On rows past 16384 tokens the kernels
    # round Q to E4M3, as sglang does: over 1042 draws at 131072 tokens their scales and sglang's
    # come to 13.4 dB at worst (5th percentile 26.8-28.6 dB), so scales take 12 dB;
    # values stay at 22.7 dB and up there.
    outputs={
        "values": TensorSpec(
            description="Each query head's gated attention, grouped E4M3FN values.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=_FP8,
            error_bounds=SqnrBound(min_sqnr_db=15.0),
        ),
        "scales": TensorSpec(
            description="One FP32 scale per row and group of 128 channels.",
            shape=("n_tokens", "n_groups"),
            dtype=_FP32,
            error_bounds=SqnrBound(min_sqnr_db=12.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GatedAttentionGroupFp8QuantReference(),
    baseline=GatedAttentionDecodeGroupFp8QuantBaseline(),
)

# The same decode where sglang hands o_proj the gated output in BF16, as for an unquantized
# o_proj (Qwen3.5's MXFP4 checkpoint keeps its attention projections in BF16).
_FP8_ATTENTION = GATED_ATTENTION_DECODE_GROUP_FP8_QUANT

GATED_ATTENTION_DECODE = OpContract(
    contract_id="gated_attention_decode@1.0",
    op_type="qwen3_5",
    description=f"{_ATTENTION_TEXT}. Unwritten slots and all other inputs are preserved.",
    axes={
        **{n: _FP8_ATTENTION.axes[n] for n in ("n_tokens", "qkv_dim", "n_kv_heads", "head_dim", "n_slots")},
        # the kernels' buffer loads address the FP32 table by 32-bit byte offsets: its 2**30
        # bytes at most
        "n_positions": axis("Rows of the cos/sin table.", 1, 2**22, is_var=True, any_size=True),
        **{n: _FP8_ATTENTION.axes[n] for n in ("n_offsets", "n_kv_tokens", "n_heads")},
        "attention_width": derived_axis("Channels of a row: n_heads * head_dim.", "n_heads * head_dim"),
    },
    constraints=(
        "(qkv_dim - 2 * n_kv_heads * head_dim) % (2 * head_dim) == 0",
        "n_heads >= 1",
        "n_heads % n_kv_heads == 0",
        "n_offsets == n_tokens + 1",
        # every row attends at least one slot, and each row writes its own slot
        "n_kv_tokens >= n_tokens",
        "n_slots >= n_tokens",
        # the pool elements that the kernels' 32-bit offsets address
        f"n_slots * n_kv_heads * head_dim < {2**32}",
        "n_positions >= 3",
    ),
    inputs=_FP8_ATTENTION.inputs,
    # sglang's own decode is lossier than the reference (see the FP8 op): aiter's
    # paged_attention_ragged rounds Q and each 256-token partition's softmax weights to E4M3
    # and keeps the partitions' outputs in BF16. An FP64 emulation of those roundings gives
    # 25.2-30.6 dB on the small test Point (16 draws) and mostly 21-27 dB at the schemas'
    # Points (64 draws at 1, 2, 4 and 8 rows, two at each other count, 23-25 dB on rows of
    # 32768-131072 tokens), down to 15.0 dB on the draws where the E4M3 Q moves one peaked
    # head; the bound admits them all. The kernels round Q to E4M3 only on rows past 8192
    # (8 rows) or 16384 tokens (1 and 4 rows), as sglang, and their PV weights to FP16 or BF16:
    # 49.8 dB and up at those Points otherwise. Kernels wrong on purpose (no gate, the gate
    # without its sigmoid, sequential mRoPE sections, no Q norm, a 128**-0.5 scale) stay under
    # 8 dB at the schemas' Points and at 12.6 dB at most on the small one.
    outputs={
        "gated": TensorSpec(
            description="Each query head's gated attention, the heads side by side: o_proj's input.",
            shape=("n_tokens", "attention_width"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=14.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GatedAttentionReference(),
    baseline=GatedAttentionDecodeBaseline(),
)

# The same decode on BF16 pools, as an engine holds them for an unquantized checkpoint at
# --kv-cache-dtype auto (Qwen3.5-35B-A3B's RL rollout engines, unsharded): K and V go into the
# pools in BF16 and are attended from there, and nothing is rounded to E4M3.
#
# The FP8 ops bound a pool by the 32-bit offsets their kernels address it with; this op does not.
# A rollout engine's pool is its max_total_num_tokens 3914526 slots and the padding slot, of 2 KV
# heads of 256: 2.0e9 elements, 4.0 GB, past the 2**31 bytes a signed 32-bit offset reaches and
# 7% under the 2**32 of an unsigned one, which a larger pool passes. A kernel therefore addresses
# a slot's row by a 64-bit pointer (the pool's base + int64 slot * the row's bytes), never by a
# 32-bit byte or element offset from the pool's base.
#
# Slot 0 is that padding slot. sglang gives it to every padding row of a CUDA graph (five requests
# in an eight-row graph: three rows at slot 0) and its store on these pools, the JIT store_cache,
# skips it, so nothing a padding row computes reaches a pool. The op states it the same way: a row
# at slot 0 writes nothing and slot 0 keeps its values, which a row may attend as any slot's. A
# padding row's output is the same computation on the slots kv_indices lists for it (sglang
# computes it so and drops it); the FP8-pool ops above, whose store writes every row, have no
# such slot.
#
# sglang's keys are the Reference's but for a rare element one BF16 ulp away (2 of 868352 over
# 78 of the draws below, at 0.015x this bound), and a plain-torch kernel's are its bits. The
# bound leaves room for a kernel whose norm lands one BF16 ulp from the Reference's: 2**-7 of the
# value before the rotation and again after it, and 2**-6 * |cos| on a rotated element that
# cancels near zero, as the FP8 ops' bound. Keys rounded to E4M3 are 2.2-3.4x past it; unrotated,
# sequentially sectioned or unnormalized keys 68x and more.
_BF16_CACHE_KEY_BOUND = ToleranceBound(absolute_tolerance=2**-5, relative_tolerance=2**-6)
GATED_ATTENTION_DECODE_BF16_CACHE = OpContract(
    contract_id="gated_attention_decode_bf16_cache@1.0",
    op_type="qwen3_5",
    description=(
        _ATTENTION_TEMPLATE.format(
            stored="in BF16",
            unless=(
                ", but a row at slot 0 writes nothing (the pools' padding slot, which every padding "
                "row of a CUDA graph names)"
            ),
        )
        + ". A padding row attends its slots as any row does, and no row attends more than max_kv_len "
        "slots. kv_indices may hold entries past kv_indptr's last offset, which no row attends. "
        "Unwritten slots, slot 0 among them, and all other inputs are preserved."
    ),
    # the FP8-pool BF16 op bounds the cos/sin table by its kernels' 32-bit offsets into it; this op does not
    axes={**GATED_ATTENTION_DECODE.axes, "n_positions": _FP8_ATTENTION.axes["n_positions"]},
    attrs={
        # sglang sizes paged_attention_ragged's launch by the longest request its decode graph serves,
        # a partition per 256 tokens: a graph for requests up to 4096 tokens (16 partitions), one up to
        # 32768 (128), one for the context (1024 at 262144), picked by the batch's host lengths. The
        # call's graph is host metadata, so the route hands its longest request and the Baseline
        # launches its partitions: a schema is measured against the launch sglang makes for its rows,
        # and no row is longer than that launch covers.
        "max_kv_len": attr(
            "The most slots any row attends: the longest request of the decode graph that makes the "
            "call (sglang's partition bucket, else its context length), rounded up to one of these.",
            4096,
            32768,
            131072,
            262144,
            default=4096,
            param_name="max_kv_len",
        ),
    },
    constraints=(
        "(qkv_dim - 2 * n_kv_heads * head_dim) % (2 * head_dim) == 0",
        "n_heads >= 1",
        "n_heads % n_kv_heads == 0",
        "n_offsets == n_tokens + 1",
        # every row attends at least one slot, and each row but a padding row writes its own slot
        "n_kv_tokens >= n_tokens",
        "n_slots >= n_tokens",
        "n_positions >= 3",
    ),
    inputs={
        **_FP8_ATTENTION.inputs,
        # a graph's padding rows all name slot 0, the requests' rows a slot each: batches with padding
        # rows are drawn beside full ones
        "cache_locations": _tensor(
            "Each row's KV pool slot; 0, the padding slot, on a padding row.",
            ("n_tokens",),
            _INT64,
            distribution=PaddedSlotsDistribution(hi="n_slots - 1"),
        ),
        "key_cache": _tensor(
            "This layer's key pool.",
            ("n_slots", "n_kv_heads", "head_dim"),
            _BF16,
            mutable=True,
            bound=_BF16_CACHE_KEY_BOUND,
        ),
        # A decode graph hands kv_indices as its buffer, max_running_requests x context_len entries
        # (128 x 262144 and a row to spare, 33554560, in a rollout engine), of which kv_indptr
        # addresses the requests' own slots: its last offset lies anywhere within the buffer. A
        # kernel whose work follows the buffer's length and not that offset is tens of times slower
        # there than on a buffer the rows fill (a rollout sweep: 4.3 -> 76 ms a decode step at 1
        # request), so the rows are drawn at a rollout's lengths whatever the buffer's: requests that
        # grow from 3K to 8K tokens, 3072 slots a row on average in the graph of requests up to 4096
        # and 6144 in the graphs past it.
        "kv_indptr": _tensor(
            "Where each row's slots start in kv_indices, then where the last row's end.",
            ("n_offsets",),
            _INT32,
            distribution=PrefixCuSeqlensDistribution(
                min_seqlen=1,
                max_seqlen="max_kv_len",
                limit="n_kv_tokens",
                drawn_seqlen="min(3 * max_kv_len // 4, 6144)",
            ),
        ),
        # a row's V is projected_qkv's own BF16
        "value_cache": _tensor(
            "This layer's value pool.",
            ("n_slots", "n_kv_heads", "head_dim"),
            _BF16,
            mutable=True,
            bound=_EXACT,
        ),
    },
    # sglang's own decode on BF16 pools (aiter's paged_attention_ragged told "auto") rounds nothing
    # to E4M3. Against the Reference, on an MI355X with sglang 1.0.0, it comes to 49.4-52.6 dB on
    # the small test Point (32 draws) and to 48.1-51.6 dB at Qwen3.5-35B-A3B's unsharded Points
    # (16 query heads on 2 KV heads; 1, 8, 32 and 128 rows of 4096 slots each on average, 8 draws
    # each, 2 of them in a pool of 3914527 slots; 1 and 4 rows of 32768 slots and 1 row of 131072,
    # 8 draws), its worst row at 47.1 dB; its values are the Reference's bit for bit, its keys
    # within one BF16 ulp, and no other slot changes. What it loses is its softmax weights'
    # rounding to BF16: the Reference with those weights in BF16 comes to 48.2-52.6 dB, with them
    # in FP16 to 55.5-63.0 dB, and a plain-torch FP32 kernel to 75.9 dB and up. The bound sits
    # 3 dB under sglang's lowest draw, at GEMM_BF16_SNR's 45 dB, not the 6-7 dB of the FP8 ops:
    # these rows feed the log-probs an RL trainer compares with its own, so a kernel may be little
    # lossier than sglang is. What the FP8 ops round stays far under it (Q in E4M3 25.5-32.6 dB,
    # softmax weights in E4M3 0.4-33.8 dB; K and V in E4M3 fail the pools' bounds), and kernels
    # wrong on purpose (no gate, the gate without its sigmoid, no Q norm, sequential mRoPE
    # sections, no RoPE, a 128**-0.5 scale) stay under 6 dB at those Points and under 12 dB on the
    # small one.
    #
    # One thing the drawn inputs, the FP8 ops' but for the padding rows, show only in a small pool.
    # kv_indices are drawn apart from cache_locations, so in a real pool few rows attend a slot the
    # call writes (none in the draws of 1 and 8 rows): a kernel that attends before it writes fails
    # only where one does (41 dB and under then). In a pool of 2 slots a row, where half of what a
    # row attends the call writes, it is under 0 dB (8 draws at those row counts; the plain-torch
    # kernel 75.8 dB and up): a schema that lists such a pool beside the real one checks that
    # order, and with it that a padding row's slot 0, which the rows there attend, keeps its values.
    # sglang there, on a decode graph's buffer of 33554560 entries with rows of 3072 or 6144 slots
    # on average, padding rows in half the draws (1 to 128 rows, 171 draws): 51.9-57.8 dB, both
    # pools the Reference's bit for bit, slot 0 as it was handed.
    outputs={
        "gated": TensorSpec(
            description="Each query head's gated attention, the heads side by side: o_proj's input.",
            shape=("n_tokens", "attention_width"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=45.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GatedAttentionBf16CacheReference(),
    baseline=GatedAttentionDecodeBf16CacheBaseline(),
)

# Prefill of fresh sequences (no cached prefix): each row attends its own sequence's rows up to
# itself, whose keys and values it has just written, so cu_seqlens alone gives what it reads.
_PREFILL_ATTENTION_TEXT = (
    "Qwen3.5 full-attention prefill of fresh sequences on one rank, between qkv_proj and "
    "o_proj. projected_qkv holds each query head's query then its output gate, then the KV "
    "heads' keys, then their values. Q and K are RMS-normalized per head with weight 1 + norm "
    "weight and rounded to BF16; each head's first 64 channels take NeoX RoPE, rounded to "
    "BF16, whose frequency f in [0, 32) reads positions[1] when f % 3 == 1 and f < 33, "
    "positions[2] when f % 3 == 2 and f < 30, else positions[0], in cos_sin_cache's row of 32 "
    "cosines then 32 sines. Each row writes its K and V, cast to E4M3FN, at its distinct "
    "cache_locations slot of key_cache and value_cache. cu_seqlens partitions the rows into "
    "sequences with actual maximum max_seq_len and no cached prefix: query head h of a row "
    "attends, through KV head h // (n_heads // n_kv_heads), the written slots of its "
    "sequence's rows up to itself with scores q . k * scale; the softmax-weighted sum of "
    "their values is rounded to BF16, multiplied by sigmoid of the gate and rounded to BF16"
)
_PREFILL_ATTENTION_AXES = {
    "n_tokens": axis("Prefill rows.", 1, 16384, is_var=True),
    **{n: _FP8_ATTENTION.axes[n] for n in ("qkv_dim", "n_kv_heads", "head_dim", "n_slots")},
    "n_positions": GATED_ATTENTION_DECODE.axes["n_positions"],
    "n_starts": axis("Sequence boundaries: sequences + 1.", 2, 2048, is_var=True),
    "n_heads": _FP8_ATTENTION.axes["n_heads"],
}
_PREFILL_ATTENTION_CONSTRAINTS = (
    "(qkv_dim - 2 * n_kv_heads * head_dim) % (2 * head_dim) == 0",
    "n_heads >= 1",
    "n_heads % n_kv_heads == 0",
    "n_tokens >= n_starts + max_seq_len - 2",
    "n_tokens <= (n_starts - 1) * max_seq_len",
    "n_slots >= n_tokens",
    "n_positions >= 3",
)
_PREFILL_ATTENTION_ATTRS = {
    "max_seq_len": attr(
        "Actual maximum sequence length.",
        1024,
        32,
        2048,
        3072,
        4096,
        5120,
        6144,
        7168,
        8192,
        10240,
        12288,
        14336,
        16384,
        default=1024,
        param_name="max_seq_len",
    ),
}
# Over thousands of rows a key's BF16 norm and RoPE, one ulp from the reference's, can round two
# FP8 steps away, near zero as the decode ops' bound; a wrong slot or an unrotated key is still far
# past this bound.
_PREFILL_CACHE_BOUND = ToleranceBound(absolute_tolerance=2**-5, relative_tolerance=0.25 + 2**-3)
_PREFILL_ATTENTION_INPUTS = {
    **{
        n: _FP8_ATTENTION.inputs[n]
        for n in (
            "projected_qkv",
            "q_norm_weight",
            "k_norm_weight",
            "positions",
            "cos_sin_cache",
            "cache_locations",
        )
    },
    **{
        n: _tensor(
            f"This layer's {n.split('_')[0]} pool.",
            ("n_slots", "n_kv_heads", "head_dim"),
            _FP8,
            mutable=True,
            bound=_PREFILL_CACHE_BOUND,
        )
        for n in ("key_cache", "value_cache")
    },
    "cu_seqlens": _tensor(
        "Cumulative sequence boundaries.",
        ("n_starts",),
        _INT32,
        distribution=BoundedCuSeqlensDistribution(total="n_tokens", max_seqlen="max_seq_len"),
    ),
    **{n: _FP8_ATTENTION.inputs[n] for n in ("eps", "scale")},
}

# sglang's own fresh prefill (flash_attn_varlen_fp8_pertensor_func) attends Q, K and V cast to
# E4M3FN; the bounds are the decode ops'.
GATED_ATTENTION_PREFILL_GROUP_FP8_QUANT = OpContract(
    contract_id="gated_attention_prefill_group_fp8_quant@1.0",
    op_type="qwen3_5",
    description=(
        f"{_PREFILL_ATTENTION_TEXT}, then quantized in groups of 128 channels to E4M3FN "
        "with scale=max(amax,1e-10)/448. Unwritten slots and all other inputs are preserved."
    ),
    axes={
        **_PREFILL_ATTENTION_AXES,
        "n_groups": _FP8_ATTENTION.axes["n_groups"],
    },
    attrs=_PREFILL_ATTENTION_ATTRS,
    constraints=(
        *_PREFILL_ATTENTION_CONSTRAINTS,
        "(n_heads * head_dim) % 128 == 0",
    ),
    inputs=_PREFILL_ATTENTION_INPUTS,
    outputs=_FP8_ATTENTION.outputs,
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GatedAttentionGroupFp8QuantReference(),
    baseline=GatedAttentionPrefillGroupFp8QuantBaseline(),
)

GATED_ATTENTION_PREFILL = OpContract(
    contract_id="gated_attention_prefill@1.0",
    op_type="qwen3_5",
    description=f"{_PREFILL_ATTENTION_TEXT}. Unwritten slots and all other inputs are preserved.",
    axes={
        **_PREFILL_ATTENTION_AXES,
        "attention_width": GATED_ATTENTION_DECODE.axes["attention_width"],
    },
    attrs=_PREFILL_ATTENTION_ATTRS,
    constraints=_PREFILL_ATTENTION_CONSTRAINTS,
    inputs=_PREFILL_ATTENTION_INPUTS,
    outputs=GATED_ATTENTION_DECODE.outputs,
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism="bitwise"),
    reference=GatedAttentionReference(),
    baseline=GatedAttentionPrefillBaseline(),
)

CONTRACTS = (
    GDN_PREFILL_GROUP_FP8_QUANT,
    GDN_PREFILL,
    GDN_PREFILL_SIGMOID_GATE,
    GDN_DECODE_GROUP_FP8_QUANT,
    GDN_DECODE,
    GDN_DECODE_SLICED,
    GDN_VERIFY_GROUP_FP8_QUANT,
    GDN_VERIFY_TOKEN_FP8_QUANT,
    GDN_VERIFY,
    GDN_REPLAY_VERIFY_TOKEN_FP8_QUANT,
    GDN_REPLAY_COMMIT,
    GDN_PREFILL_CORE,
    GDN_SIGMOID_NORM_TOKEN_FP8_QUANT,
    GATED_ATTENTION_DECODE_GROUP_FP8_QUANT,
    GATED_ATTENTION_DECODE,
    GATED_ATTENTION_DECODE_BF16_CACHE,
    GATED_ATTENTION_PREFILL_GROUP_FP8_QUANT,
    GATED_ATTENTION_PREFILL,
)
