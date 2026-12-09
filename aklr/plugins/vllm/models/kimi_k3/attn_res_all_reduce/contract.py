# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's attention residual on a tensor-parallel partial: a decoder layer's two residual reads (before attention
and before the MLP) and the model's last one, each with the all-reduce of the output before it (o_proj's, the MoE
tail's) left to it, as vLLM runs them unreduced in its fused all-reduce path (``KimiDecoderLayer``'s
``_apply_attn_res`` on a partial, ``linear.py``).

It has ``ranks="tp_size"``, as ``kimi_k3_latent_moe_tail``: every rank of the group calls it once, on its own partial;
out, p and the bank row come out the same on every rank. Past the all-reduce it is ``kimi_k3_attn_res@1.0`` on the
reduced rows: the same attributes, weights and bounds. kimi_k3_attn_res_all_reduce_fp8@1.0 is the read whose linear after
it takes fp8 per token (a KDA layer's in-projection in vLLM's MI355X recipe): its out quantized per token as
``kimi_k3_attn_res_fp8@1.0``'s."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.attn_res.contract import KIMI_K3_ATTN_RES, KIMI_K3_ATTN_RES_FP8
from aklr.plugins.vllm.models.kimi_k3.attn_res_all_reduce.baseline import (
    KimiK3AttnResAllReduceBaseline,
    KimiK3AttnResAllReduceFp8Baseline,
)
from aklr.plugins.vllm.models.kimi_k3.attn_res_all_reduce.reference import (
    KimiK3AttnResAllReduceFp8Reference,
    KimiK3AttnResAllReduceReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_ATTN_RES_ALL_REDUCE", "KIMI_K3_ATTN_RES_ALL_REDUCE_FP8"]

_RES = KIMI_K3_ATTN_RES
_EXACT = _RES.inputs["prefix"].error_bounds

KIMI_K3_ATTN_RES_ALL_REDUCE = OpContract(
    contract_id="kimi_k3_attn_res_all_reduce@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own partial. a = the sum over ranks "
        "of partial, in float32 in rank order, rounded to bf16 once; p = bf16(prefix + a) with has_prefix, else a; "
        "p is stored to prefix (whose values are not read without has_prefix). Then, as kimi_k3_attn_res@1.0 with p: "
        "rows = bank[:, :n_valid_rows] and p; each row r scores (r . (score_norm_weight * score_proj_weight)) * "
        "rsqrt(mean(r**2) + score_eps); the softmax of the scores weights the rows into mix; out = mix * "
        "rsqrt(mean(mix**2) + norm_eps) * norm_weight with a norm_weight, else mix; the means over the hidden axis. "
        "With write_bank, bank[:, n_valid_rows] = p. out, prefix and the bank come out bitwise the same on every "
        "rank. Bank rows from n_valid_rows on, but the one written, are unwritten memory in vLLM: a kernel reads none "
        "of them."
    ),
    op_type="attn_res_all_reduce",
    axes={
        # one workgroup a row whatever the count, up to the kernel's mailbox slots: a schema serving one count serves
        # them all
        "n_tokens": axis("Rows of the call, the same on every rank.", 1, 256, is_var=True, any_size=True),
        "hidden_size": _RES.axes["hidden_size"],
        "n_bank_rows": _RES.axes["n_bank_rows"],
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
        "n_valid_rows": _RES.attrs["n_valid_rows"],
        "write_bank": _RES.attrs["write_bank"],
        "has_prefix": attr(
            "Whether p adds the reduced partial to the prefix (a decoder layer's reads but the MLP's of a layer "
            "that writes the bank, whose prefix starts at its attention output).",
            True,
            False,
            default=True,
            param_name="has_prefix",
            abbrev="pre",
        ),
        "has_norm": _RES.attrs["has_norm"],
    },
    constraints=_RES.constraints,
    inputs={
        "partial": TensorSpec(
            description="This rank's partial of the layer output, not yet reduced over the group.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "prefix": TensorSpec(
            description=(
                "The running prefix: this block's layer outputs so far, read with has_prefix; p is stored back to it "
                "either way."
            ),
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            mutable=True,
            error_bounds=_EXACT,
        ),
        **{
            name: _RES.inputs[name]
            for name in ("bank", "score_norm_weight", "score_proj_weight", "norm_weight")
        },
        **{name: _RES.inputs[name] for name in ("score_eps", "norm_eps")},
    },
    outputs={
        "out": TensorSpec(
            description=_RES.outputs["out"].description,
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="partial"),
            error_bounds=_RES.outputs["out"].error_bounds,
        ),
    },
    layout_variants=_RES.layout_variants,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3AttnResAllReduceReference(),
    baseline=KimiK3AttnResAllReduceBaseline(),
)


def _with_fp8_out(contract: OpContract) -> OpContract:
    """The contract whose out is quantized per token for the fp8 linear after it, as kimi_k3_attn_res_fp8@1.0's."""
    fields = {name: getattr(contract, name) for name in type(contract).model_fields}
    fp8 = KIMI_K3_ATTN_RES_FP8
    fields.update(
        contract_id="kimi_k3_attn_res_all_reduce_fp8@1.0",
        description=contract.description + fp8.description.removeprefix(KIMI_K3_ATTN_RES.description),
        outputs=fp8.outputs,
        reference=KimiK3AttnResAllReduceFp8Reference(),
        baseline=KimiK3AttnResAllReduceFp8Baseline(),
    )
    return OpContract(**fields)


KIMI_K3_ATTN_RES_ALL_REDUCE_FP8 = _with_fp8_out(KIMI_K3_ATTN_RES_ALL_REDUCE)

CONTRACTS = (KIMI_K3_ATTN_RES_ALL_REDUCE, KIMI_K3_ATTN_RES_ALL_REDUCE_FP8)
