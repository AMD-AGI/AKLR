# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two of Qwen3.8's (sglang's qwen4_exp) steps. The QSA attention layers' prologue in Qwen3.8 (sglang's qwen4_exp), between qkv_proj and the sparse attention:
the per-head Gemma RMSNorm of Q and K, their partial NeoX (M-)RoPE and, on the decode graphs' paths (decode,
speculative verify, MTP draft), the K/V pool write that sglang's QwenSparseAttnBackend otherwise does before its
attention. sglang runs it as its fused QK-norm-and-gate kernel, its mRoPE kernel (or, with 1-D positions as the MTP
draft layer has them, its torch RoPE) and set_kv_buffer's cast and store; the output gate stays in qkv_proj's
output, where sglang's gate kernel reads it as a strided view. And the per-layer embedding (PLE) layer's prefill
tail: its depthwise dilated short convolution over every sequence's tokens back to back, from and back to the
request's slot of the short-convolution state, its SiLU and the gated value it is added to; on HIP sglang 1.0.0 runs
it with torch ops on a padded copy of the tokens, its packed Triton path being taken on CUDA only."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.qwen4_exp.baseline import (
    PleShortConvBaseline,
    QsaPrologueBaseline,
    QsaPrologueKvStoreBaseline,
)
from aklr.plugins.sglang.models.qwen4_exp.reference import (
    MROPE_SECTION,
    ROTARY_DIM,
    PleShortConvReference,
    QsaPrologueKvStoreReference,
    QsaPrologueReference,
)

__all__ = ["CONTRACTS", "PLE_SHORT_CONV", "QSA_PROLOGUE", "QSA_PROLOGUE_KV_STORE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
# A Q/K element the kernel normalizes one BF16 ulp away from the reference (2**-4 at the |x| of 8-16 that a norm
# weight of 1 + w draws) moves a rotated element by up to that ulp times |cos| + |sin| <= sqrt(2), under 2**-3; the
# A gate saw 1.13 times a 2**-5 bound on one element in 12.6 million. A pool's FP8 step is 2**-3 relative.
_ROTATED_BOUND = ToleranceBound(absolute_tolerance=2**-3, relative_tolerance=2**-6)
_CACHE_BOUND = ToleranceBound(absolute_tolerance=2**-5, relative_tolerance=0.125 + 2**-3)
# an FP8 pool holds the rotated K one FP8 step away; a BF16 pool the rotated K as checked for rotated_key, V as is
_POOL_BOUNDS = (("key_cache.dtype == 'float8_e4m3fn'", _CACHE_BOUND), (None, _ROTATED_BOUND))

_TEXT = (
    "Qwen3.8's QSA attention prologue on one rank, on qkv_proj's output viewed per head: each query head's query "
    "beside its output gate (projected_query_gate), the keys and the values. Q and K are RMS-normalized per head "
    "with weight 1 + norm weight (FP32, eps) and rounded to BF16; each head's first "
    f"{ROTARY_DIM} channels take NeoX RoPE in FP32, rounded to BF16, whose frequency f in [0, {ROTARY_DIM // 2}) "
    "reads, with three position rows (interleaved mRoPE, sections "
    f"{MROPE_SECTION}), row 1 when f % 3 == 1 and f < {3 * MROPE_SECTION[1]}, row 2 when f % 3 == 2 and "
    f"f < {3 * MROPE_SECTION[2]}, else row 0, and with one position row that row, in cos_sin_cache's row of "
    f"{ROTARY_DIM // 2} cosines then {ROTARY_DIM // 2} sines. rotated_query is the rotated Q, heads side by side"
)

_AXES = {
    "n_tokens": axis("Rows: one token each, padding rows of a CUDA graph included.", 1, 65536, is_var=True),
    "n_heads": axis("Query heads on this rank.", 1, 128),
    "n_kv_heads": axis("KV heads on this rank.", 1, 16),
    "head_dim": axis("Query, key and value head width.", 64, 512, multiple_of=64),
    "gate_dim": derived_axis("A query head's query and gate channels: 2 * head_dim.", "2 * head_dim"),
    "n_position_rows": axis(
        "Rows of positions: 3 (the target layers' mRoPE positions) or 1 (the MTP draft layer's).", 1, 3
    ),
    "n_positions": axis("Rows of the cos/sin table.", 4, 2**25, is_var=True, any_size=True),
    "q_width": derived_axis("Channels of a query row: n_heads * head_dim.", "n_heads * head_dim"),
    "k_width": derived_axis("Channels of a key row: n_kv_heads * head_dim.", "n_kv_heads * head_dim"),
}
_CONSTRAINTS = (
    "n_heads % n_kv_heads == 0",
    "n_position_rows == 1 or n_position_rows == 3",
    f"head_dim >= {ROTARY_DIM}",
)
_INPUTS = {
    "projected_query_gate": TensorSpec(
        description="qkv_proj's output, its query part per head: the head's query, then its output gate.",
        shape=("n_tokens", "n_heads", "gate_dim"),
        dtype=_BF16,
        distribution=_FINITE,
    ),
    "projected_key": TensorSpec(
        description="qkv_proj's output, its key part per KV head.",
        shape=("n_tokens", "n_kv_heads", "head_dim"),
        dtype=_BF16,
        distribution=_FINITE,
    ),
    "q_norm_weight": TensorSpec(
        description="Query RMSNorm weight, applied as 1 + weight.",
        shape=("head_dim",),
        dtype=_BF16,
        distribution=_FINITE,
    ),
    "k_norm_weight": TensorSpec(
        description="Key RMSNorm weight, applied as 1 + weight.",
        shape=("head_dim",),
        dtype=_BF16,
        distribution=_FINITE,
    ),
    "positions": TensorSpec(
        description="Each row's position: temporal, height and width rows, or one row.",
        shape=("n_position_rows", "n_tokens"),
        dtype=DTypeSpec(any_of=(DType.INT64,)),
        # sglang's mRoPE kernel (the Baseline's) reads past a position's row of the table
        distribution=IntRangeDistribution(lo=0, hi="n_positions - 4"),
    ),
    "cos_sin_cache": TensorSpec(
        description=f"Per position, the {ROTARY_DIM // 2} rotary cosines then the {ROTARY_DIM // 2} sines.",
        shape=("n_positions", ROTARY_DIM),
        dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
        distribution=_FINITE,
    ),
    "eps": ScalarSpec(
        description="Q and K RMSNorm epsilon.",
        dtype=DType.FLOAT32,
        interval=(9.999999974752427e-7, 1e-6),
        default=1e-6,
    ),
}
# qkv_proj's output comes as per-head views of one row (strided rows), as do the target layers' graphs' mRoPE
# positions, rows of a wider buffer
_VIEWS = ("projected_query_gate", "projected_key", "projected_value", "positions")


def _layouts(views):
    return LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(
                detect_facts=(LayoutFact(location="arg", name="input_storage", expected_value="row_major"),)
            ),
            "strided_rows": LayoutVariant(
                layouts={name: StridedRows() for name in views},
                detect_facts=(
                    LayoutFact(location="arg", name="input_storage", expected_value="strided_rows"),
                ),
            ),
        }
    )


_QUERY = TensorSpec(
    description="The rotated queries, heads side by side: the sparse attention's q.",
    shape=("n_tokens", "q_width"),
    dtype=_BF16,
    error_bounds=_ROTATED_BOUND,
)

QSA_PROLOGUE = OpContract(
    contract_id="qsa_prologue@1.0",
    op_type="qwen4_exp",
    description=(
        f"{_TEXT}; rotated_key the rotated K, heads side by side, which the attention backend writes to its pool. "
        "All inputs are preserved."
    ),
    axes=_AXES,
    constraints=_CONSTRAINTS,
    inputs=_INPUTS,
    outputs={
        "rotated_query": _QUERY,
        "rotated_key": TensorSpec(
            description="The rotated keys, heads side by side: the attention backend's k.",
            shape=("n_tokens", "k_width"),
            dtype=_BF16,
            error_bounds=_ROTATED_BOUND,
        ),
    },
    layout_variants=_layouts(_VIEWS[:2] + _VIEWS[3:]),
    compare=CompareSpec(determinism="bitwise"),
    reference=QsaPrologueReference(),
    baseline=QsaPrologueBaseline(),
)

QSA_PROLOGUE_KV_STORE = OpContract(
    contract_id="qsa_prologue_kv_store@1.0",
    op_type="qwen4_exp",
    description=(
        f"{_TEXT}. Each row then writes its rotated K and its V, cast to the pools' dtype as torch casts (FP8 "
        "unscaled: E4M3FN NaN past |x| = 464, which rounds beyond 448), at its cache_locations slot of key_cache and value_cache, as "
        "sglang's set_kv_buffer does before the attention; slot 0, the CUDA graphs' padding slot that sglang's "
        "store skips, is never written. Unwritten slots and all other inputs are preserved."
    ),
    axes={
        **_AXES,
        "n_slots": axis("Rows of the KV pools.", 1, 2**31 - 1, is_var=True, any_size=True),
    },
    constraints=(*_CONSTRAINTS, "n_slots >= n_tokens"),
    inputs={
        **_INPUTS,
        "projected_value": TensorSpec(
            description="qkv_proj's output, its value part per KV head.",
            shape=("n_tokens", "n_kv_heads", "head_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "cache_locations": TensorSpec(
            description="Each row's KV pool slot.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64, DType.INT32)),
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
        ),
        "key_cache": TensorSpec(
            description="This layer's key pool.",
            shape=("n_slots", "n_kv_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN, DType.BFLOAT16)),
            distribution=_FINITE,
            mutable=True,
            error_bounds=_POOL_BOUNDS,
        ),
        "value_cache": TensorSpec(
            description="This layer's value pool, as the key pool.",
            shape=("n_slots", "n_kv_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="key_cache"),
            distribution=_FINITE,
            mutable=True,
            error_bounds=_POOL_BOUNDS,
        ),
    },
    outputs={"rotated_query": _QUERY},
    layout_variants=_layouts(_VIEWS),
    compare=CompareSpec(determinism="bitwise"),
    reference=QsaPrologueKvStoreReference(),
    baseline=QsaPrologueKvStoreBaseline(),
)

_INT64 = DTypeSpec(any_of=(DType.INT64,))
# out is the gated value plus a SiLU of a float32 sum of four products, rounded once to BF16: half a BF16 ulp
# relative; sglang rounds the convolution and the SiLU to BF16 too, a few ulps from the float32 sum
_PLE_OUT_BOUND = ToleranceBound(absolute_tolerance=2**-8, relative_tolerance=2**-7)

PLE_SHORT_CONV = OpContract(
    contract_id="ple_short_conv@1.0",
    op_type="qwen4_exp",
    description=(
        "Qwen3.8's PLE layer after its gate, over a prefill's sequences back to back: sequence s owns rows "
        "query_start_loc[s]:query_start_loc[s + 1] of x and slot state_indices[s] of conv_state. Per channel c, "
        "sequence s's window is conv_state[state_indices[s], c, :] (state_len inputs, oldest first) rounded to BF16, "
        "as sglang hands it to the convolution, then its rows' "
        "x[:, c], then zeros; row t, at offset i of its sequence, has out[t, c] = residual[t, c] + silu(z), "
        "z = sum_j weight[c, 0, j] * window[i + j * dilation] in float32, rounded once to BF16. Rows past the "
        "last sequence's end get zeros. Then, for every sequence of length > 0, window[length:length + state_len] "
        "is written to conv_state[state_indices[s]] and window[track_offsets[s]:track_offsets[s] + state_len] to "
        "conv_state[track_indices[s]], both read from the window as the call found it; slot 0, sglang's reserved "
        "padding slot, is never written. Other slots and all other inputs are preserved."
    ),
    axes={
        # one schema serves every prefill
        "n_tokens": axis(
            "Rows: the prefill's tokens, every sequence's back to back.",
            1,
            131072,
            is_var=True,
            any_size=True,
        ),
        "n_seqs": axis("Sequences of the prefill.", 1, 1024, is_var=True, any_size=True),
        "n_offsets": axis("Sequence offsets: sequences + 1.", 2, 1025, is_var=True, any_size=True),
        # reached through state_indices and track_indices: any pool size serves
        "n_slots": axis("Slots of the short-convolution state pool.", 3, 2**24, is_var=True, any_size=True),
        "channels": axis(
            "Convolved channels: hyper-connection streams times hidden size.", 128, 16384, multiple_of=128
        ),
        "width": axis("The convolution's taps.", 2, 8),
        "state_len": axis("Inputs a slot keeps: (width - 1) * dilation.", 1, 16),
        "dilation": derived_axis(
            "Rows between taps: the PLE layer's n-gram size.", "state_len // (width - 1)"
        ),
    },
    constraints=(
        "n_offsets == n_seqs + 1",
        "n_seqs <= n_tokens",
        "n_slots >= 2 * n_seqs + 1",
        "state_len % (width - 1) == 0",
    ),
    inputs={
        "x": TensorSpec(
            description="The convolution's input rows: the normalized gated value, streams side by side.",
            shape=("n_tokens", "channels"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": TensorSpec(
            description="The gated value the convolution's SiLU is added to, streams side by side.",
            shape=("n_tokens", "channels"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "weight": TensorSpec(
            description="Each channel's taps, the oldest input's first (the depthwise Conv1d's weight).",
            shape=("channels", 1, "width"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "conv_state": TensorSpec(
            description="This layer's short-convolution state pool: per slot and channel, its last state_len "
            "inputs, oldest first.",
            shape=("n_slots", "channels", "state_len"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32)),
            distribution=_FINITE,
            mutable=True,
            # copies of BF16 inputs
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "state_indices": TensorSpec(
            description="Each sequence's working slot, distinct; 0 is the padding slot, never written.",
            shape=("n_seqs",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=1, hi="n_seqs", distinct=True),
        ),
        "query_start_loc": TensorSpec(
            description="Where each sequence's rows start, then where the last ends.",
            shape=("n_offsets",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_tokens"),
        ),
        "track_indices": TensorSpec(
            description="Each sequence's tracking slot, which the prefix cache keeps; 0 (no tracking) is never "
            "written. Its nonzero slots are distinct and none is a working slot.",
            shape=("n_seqs",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo="n_seqs + 1", hi="n_slots - 1", distinct=True),
        ),
        "track_offsets": TensorSpec(
            description="Each sequence's tracked boundary: the rows of the sequence its tracking slot covers.",
            shape=("n_seqs",),
            dtype=_INT64,
            # at most a sequence's rows: every sequence keeps at least one row
            distribution=IntRangeDistribution(lo=0, hi="n_tokens - n_seqs + 1"),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="residual + silu(the convolution), streams side by side; zeros past the last sequence.",
            shape=("n_tokens", "channels"),
            dtype=_BF16,
            error_bounds=_PLE_OUT_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(
                detect_facts=(LayoutFact(location="arg", name="state_storage", expected_value="row_major"),)
            ),
            # sglang's unified state arena: a slot's channels and inputs dense, slots an arena entry apart
            "strided_rows": LayoutVariant(
                layouts={"conv_state": StridedRows()},
                detect_facts=(
                    LayoutFact(location="arg", name="state_storage", expected_value="strided_rows"),
                ),
            ),
        }
    ),
    compare=CompareSpec(determinism="bitwise"),
    reference=PleShortConvReference(),
    baseline=PleShortConvBaseline(),
)

CONTRACTS = (QSA_PROLOGUE, QSA_PROLOGUE_KV_STORE, PLE_SHORT_CONV)
