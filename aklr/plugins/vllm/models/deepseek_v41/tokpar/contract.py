# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's decoder layers on a decode step of 12 to 48 rows, token parallel over the TP group: rank r
owns the rows r n / tp_size .. (r + 1) n / tp_size of the step's n, and the residual stream between two layers is
valid on each rank's own rows alone. Each layer's call reads its inputs' own rows (the stream, its mixes) and writes
its outputs' own rows; the rows every rank needs inside a layer (q's latent, the window records, the MoE's input, an
index source's normed input and qr) go between the ranks inside its launches, and the sums of the sublayers reach
each row's owner alone. Every rank writes every row's record into its own SWA pool, as vLLM's layers do.

- deepseek_v41_tokpar_layer: a layer that does not index (deepseek_v41_mono_layer's computation).
- deepseek_v41_tokpar_front / _back: an index source's two halves, around vLLM's selection, which reads the front's
  normed input and qr on every row and writes the top-k the back's attention reads. The back runs wq_b on qr, so
  that q's latent goes between the ranks under the selection.
- deepseek_v41_row_gather: the step's last hidden state and the DSpark draft's three captures, each rank's own rows
  put on every rank, after the last layer.

Each has ``ranks="tp_size"``: every rank of the group calls it once, on its own inputs."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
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
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.contract import DEEPSEEK_V41_MONO_LAYER
from aklr.plugins.vllm.models.deepseek_v41.tokpar.baseline import (
    RowGatherBaseline,
    TokparBackBaseline,
    TokparFrontBaseline,
    TokparLayerBaseline,
)
from aklr.plugins.vllm.models.deepseek_v41.tokpar.reference import (
    HC,
    HIDDEN,
    MAX_ROWS,
    MIN_ROWS,
    Q_RANK,
    SLABS,
    RowGatherReference,
    TokparBackReference,
    TokparFrontReference,
    TokparLayerReference,
)

__all__ = [
    "CONTRACTS",
    "DEEPSEEK_V41_ROW_GATHER",
    "DEEPSEEK_V41_TOKPAR_BACK",
    "DEEPSEEK_V41_TOKPAR_FRONT",
    "DEEPSEEK_V41_TOKPAR_LAYER",
]

_MONO = DEEPSEEK_V41_MONO_LAYER
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_STREAM_BOUND = ((None, tolerance(DType.BFLOAT16)),)
_OWN = (
    "Rank r's rows are r n_tokens / tp_size .. (r + 1) n_tokens / tp_size; the stream and its mixes are read on them "
    "alone, the outputs written on them alone (the rest left as they are)."
)
_TOKENS = axis(
    f"Rows in this call: the step's tokens, from {MIN_ROWS} (three a rank) to vLLM's mono decode's widest step.",
    MIN_ROWS,
    MAX_ROWS,
    is_var=True,
)
_REQUESTS = axis("Rows of the compressed block table.", 1, MAX_ROWS, is_var=True, any_size=True)
_ROWS_CONSTRAINT = "n_tokens % tp_size == 0"
_HANDOFF = ("x_partial", "out_partial", "shard_in", "shard_out")


def _layout(name):
    return (LayoutFact(location="arg", name="layout", expected_value=name),)


def _variants(names):
    """deepseek_v41_mono_layer's layout variants on ``names``, the tensors of a contract they name."""
    by_name = {}
    for variant, spec in _MONO.layout_variants.by_name.items():
        layouts = {n: v for n, v in spec.layouts.items() if n in names}
        by_name[variant] = LayoutVariant(layouts=layouts, detect_facts=_layout(variant))
    return LayoutVariantsSpec(by_name=by_name)


def _hand_off(description, shape, dtype, distribution=None):
    """An output of the front and an input of the back: every rank passes alike what its front wrote."""
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution or FiniteDistribution(),
        shared=True,
    )


_MID_SPECS = {
    "residual_mid": (
        "The attention seam's four streams, the owed post folded in.",
        ("n_tokens", HC, HIDDEN),
        _BF16,
        _MONO.inputs["residual"].distribution,
    ),
    "post_mid": (
        "The attention sublayer's post: 2 sigmoid(mix), its output's weight in each stream.",
        ("n_tokens", HC),
        _FP32,
        _MONO.inputs["post"].distribution,
    ),
    "comb_mid": (
        "The attention sublayer's comb: the Sinkhorn-normalized stream mix.",
        ("n_tokens", HC, HC),
        _FP32,
        _MONO.inputs["comb"].distribution,
    ),
    "pre_mid": (
        "The attention seam's pre: each stream's weight in the FFN seam's layer input.",
        ("n_tokens", HC),
        _FP32,
        _MONO.inputs["pre"].distribution,
    ),
}

_LAYER_INPUTS = {name: spec for name, spec in _MONO.inputs.items() if name not in _HANDOFF}

DEEPSEEK_V41_TOKPAR_LAYER = OpContract(
    contract_id="deepseek_v41_tokpar_layer@1.0",
    description=(
        "deepseek_v41_mono_layer token parallel, on a step of 12 to 48 rows, without its hand-off flags: the same "
        "computation of every output, which each rank writes on its own rows, but for wqkv_a's input: the MXFP8 of "
        "the normed input, as vLLM's K1 quantizes it past one token tile. "
        + _OWN
        + " Every row's KV record is "
        "written into swa_cache, and with capture each own row of aux."
    ),
    op_type="tokpar",
    axes={**_MONO.axes, "n_tokens": _TOKENS, "n_requests": _REQUESTS},
    attrs=_MONO.attrs,
    constraints=(*_MONO.constraints, _ROWS_CONSTRAINT),
    inputs=_LAYER_INPUTS,
    outputs=_MONO.outputs,
    layout_variants=_MONO.layout_variants,
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=TokparLayerReference(),
    baseline=TokparLayerBaseline(),
)

_FRONT_INPUTS = (
    "x", "residual", "post", "comb", "pre", "positions", "slots", "swa_cache", "hc_fn", "hc_scale", "hc_base",
    "norm_weight", "wqkv", "wqkv_scale", "q_norm_weight", "kv_norm_weight", "cos_sin",
)  # fmt: skip

DEEPSEEK_V41_TOKPAR_FRONT = OpContract(
    contract_id="deepseek_v41_tokpar_front@1.0",
    description=(
        "An index source's front, token parallel, on a step of 12 to 48 rows: deepseek_v41_mono_layer's fold, "
        "attention seam and front up to q_norm (wqkv_a's input the MXFP8 of normed, as deepseek_v41_tokpar_layer's), "
        "each rank's on its own rows (" + _OWN + "), handed to vLLM's selection and to "
        "deepseek_v41_tokpar_back, which runs wq_b. Every row's KV record is written into swa_cache; normed (the "
        "seam's RMSNorm output, the selection's input) and qr (q_norm's output, the selection's and wq_b's) on every "
        "row; the seam's streams and mixes (residual_mid, post_mid, comb_mid, pre_mid) on the rank's rows."
    ),
    op_type="tokpar",
    axes={name: _MONO.axes[name] for name in ("n_positions", "n_swa_pages", "swa_page")}
    | {"n_tokens": _TOKENS},
    attrs={"fold": _MONO.attrs["fold"], "tp_size": _MONO.attrs["tp_size"]},
    constraints=(_ROWS_CONSTRAINT,),
    inputs={
        name: (
            _MONO.inputs[name].model_copy(update={"same_buffer_as": ()})
            if name == "swa_cache"
            else _MONO.inputs[name]
        )
        for name in _FRONT_INPUTS
    },
    outputs={
        **{
            name: TensorSpec(description=description, shape=shape, dtype=dtype, error_bounds=_STREAM_BOUND)
            for name, (description, shape, dtype, _) in _MID_SPECS.items()
        },
        "normed": TensorSpec(
            description="The attention seam's layer input through RMSNorm by norm_weight, every row.",
            shape=("n_tokens", HIDDEN),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
        "qr": TensorSpec(
            description="q_norm's output, every row: the indexer's query input and wq_b's.",
            shape=("n_tokens", Q_RANK),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        ),
    },
    layout_variants=_variants(_FRONT_INPUTS),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=TokparFrontReference(),
    baseline=TokparFrontBaseline(),
)

_BACK_LAYER_INPUTS = (
    "positions", "slots", "window_slots", "window_lens", "token_to_req", "wqb", "wqb_scale", "cos_sin", "sink",
    "woa", "woa_scale",
    "wob", "wob_scale", "ffn_hc_fn", "ffn_hc_scale", "ffn_hc_base", "ffn_norm_weight", "router_weight",
    "correction_bias", "w13", "w13_scale", "w2", "w2_scale", "shared_gate_up", "shared_gate_up_scale",
    "shared_down", "shared_down_scale",
)  # fmt: skip
_BACK_INPUTS = {
    "qr": _hand_off("The front's qr: q_norm's output, every row.", ("n_tokens", Q_RANK), _BF16),
    **{name: _hand_off(*spec) for name, spec in _MID_SPECS.items()},
    **{name: _MONO.inputs[name] for name in _BACK_LAYER_INPUTS},
    "swa_cache": _MONO.inputs["swa_cache"].model_copy(
        update={"mutable": False, "error_bounds": (), "same_buffer_as": ()}
    ),
    "topk_indices": _MONO.inputs["topk_indices"].model_copy(
        update={
            "description": (
                "vLLM's selection: each row's top-512 compressed rows, local to its request's compressed blocks; "
                "-1: none."
            ),
            "distribution": ((None, IntRangeDistribution(lo=-1, hi="n_table_blocks * comp_page - 1")),),
        }
    ),
    "comp_cache": _MONO.inputs["comp_cache"].model_copy(update={"present_when": None}),
    "comp_block_table": _MONO.inputs["comp_block_table"].model_copy(
        update={"distribution": ((None, IntRangeDistribution(lo=0, hi="n_comp_pages - 1")),)}
    ),
}

DEEPSEEK_V41_TOKPAR_BACK = OpContract(
    contract_id="deepseek_v41_tokpar_back@1.0",
    description=(
        "An index source's back, token parallel, on a step of 12 to 48 rows: deepseek_v41_mono_layer's wq_b on every "
        "row's qr (q, this rank's heads, its rope dims turned), attention (ratio 2 or 1, each row's keys its first "
        "min((position + 1) // ratio, 512) top-k indices, then its window), wo_a, wo_b and the group's sum, FFN seam "
        "and MoE and the group's last sum, on deepseek_v41_tokpar_front's hand-offs: the FFN seam folds the "
        "attention's output into residual_mid by post_mid and comb_mid and weights the layer input by pre_mid. "
        + _OWN
        + " swa_cache is read, never written."
    ),
    op_type="tokpar",
    axes={
        **_MONO.axes,
        "n_tokens": _TOKENS,
        "n_requests": _REQUESTS,
    },
    attrs={
        "ratio": attr("The layer's compress ratio.", 2, 1, default=2, param_name="ratio"),
        "topk": _MONO.attrs["topk"],
        "tp_size": _MONO.attrs["tp_size"],
    },
    constraints=(*(c for c in _MONO.constraints if "ratio" not in c), _ROWS_CONSTRAINT),
    inputs=_BACK_INPUTS,
    outputs=_MONO.outputs,
    layout_variants=_variants(_BACK_INPUTS),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=TokparBackReference(),
    baseline=TokparBackBaseline(),
)

_SLAB_NAMES = ("hidden", "aux_0", "aux_1", "aux_2")

DEEPSEEK_V41_ROW_GATHER = OpContract(
    contract_id="deepseek_v41_row_gather@1.0",
    description=(
        f"The {SLABS} tensors a token-parallel step ends with, each rank's own rows put on every rank: rows[s] is "
        "the s-th of hidden, aux_0, aux_1 and aux_2, its rows r n_tokens / tp_size .. (r + 1) n_tokens / tp_size "
        "rank r's, bit for bit; each rank reads its own rows of its inputs alone."
    ),
    op_type="tokpar",
    axes={"n_tokens": _TOKENS},
    attrs={"tp_size": _MONO.attrs["tp_size"]},
    constraints=(_ROWS_CONSTRAINT,),
    inputs={
        name: TensorSpec(
            description=description,
            shape=("n_tokens", HIDDEN),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        )
        for name, description in zip(
            _SLAB_NAMES,
            (
                "The step's last hidden state (the model's normed output).",
                "The DSpark draft's first capture.",
                "Its second.",
                "Its third.",
            ),
            strict=True,
        )
    },
    outputs={
        "rows": TensorSpec(
            description="The four tensors' every row, stacked in input order.",
            shape=(SLABS, "n_tokens", HIDDEN),
            dtype=_BF16,
            error_bounds=_EXACT,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=RowGatherReference(),
    baseline=RowGatherBaseline(),
)

CONTRACTS = (
    DEEPSEEK_V41_TOKPAR_LAYER,
    DEEPSEEK_V41_TOKPAR_FRONT,
    DEEPSEEK_V41_TOKPAR_BACK,
    DEEPSEEK_V41_ROW_GATHER,
)
