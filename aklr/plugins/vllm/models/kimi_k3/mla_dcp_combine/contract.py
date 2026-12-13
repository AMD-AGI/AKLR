# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's MLA decode context parallel merge in vLLM 0.35.0 (``dcp_a2a_lse_reduce``, ``v1/attention/ops/dcp.py``):
each rank of the DCP group holds every head's attention partials over its own KV shard and their LSE, and keeps its
own heads of the merge. vLLM packs them, exchanges them in one RCCL all-to-all and merges them by LSE weight; the op
is those three launches as one. Two calls of an MLA layer's decode reach it: at 8 rows and more vLLM merges the
value rows its W_UV projection made of every head (``dcp_a2a_v_up_proj_lse_reduce``: 128 values a head), below 8
the latent before it projects this rank's heads (512 values a head).

It has ``ranks="tp_size"``, as ``kimi_k3_latent_moe_tail``: every rank of the group calls it once, on its own
partials; rank r's out is its heads' merge."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CuSeqlensDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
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
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.mla_dcp_combine.baseline import KimiK3VllmDcpCombineBaseline
from aklr.plugins.vllm.models.kimi_k3.mla_dcp_combine.reference import KimiK3VllmDcpCombineReference

__all__ = ["CONTRACTS", "KIMI_K3_VLLM_DCP_COMBINE"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_VLLM_DCP_COMBINE = OpContract(
    contract_id="kimi_k3_vllm_dcp_combine@1.0",
    description=(
        "A Kimi-K3 MLA layer's decode context parallel merge on one rank of the group, as vLLM 0.35.0's "
        "dcp_a2a_lse_reduce makes it (no LSE returned). Every rank r of the group calls the op once, with its "
        "partials of every head over its own KV shard and their LSE; rank r owns heads r * heads / tp_size on. "
        "Rank q's l_q of a row its shard has no key for is -inf, whatever its lse holds (vLLM's empty-shard "
        "mask): a row from query_start_loc[n_seqs] on, or a row of a sequence s (query_start_loc[s] <= row < "
        "query_start_loc[s + 1]) whose seq_lens[s] on rank q is 0. For each row and owned head: l_q = rank q's lse there, a NaN or +inf "
        "taken as -inf; top = the largest l_q, 0 when all are -inf; g = log(sum_q exp(l_q - top)) + top; w_q = "
        "exp(l_q - g), 0 where NaN (base_e; else 2** and log2); out = sum_q w_q * partials_q in float32, a partial "
        "whose w_q is 0 taken as 0, rounded to bf16 once; the owned heads side by side."
    ),
    op_type="mla_dcp_combine",
    axes={
        "n_tokens": axis(
            "Rows of the call: the step's tokens, a graph's padding with them.", 1, 384, is_var=True
        ),
        "heads": axis(
            "The layer's attention heads, every one of which each rank's partials hold.",
            8,
            256,
            multiple_of=8,
        ),
        "head_dim": axis(
            "A head's width: 128 (the value rows, projected before the merge) or 512 (the latent, after it).",
            128,
            512,
            multiple_of=128,
        ),
        # a mask's row count is a kernel argument: a schema serving one count serves them all
        "n_seqs": axis("The step's sequences.", 0, 384, is_var=True, any_size=True),
        "n_bounds": axis(
            "query_start_loc's entries: a sequence's start, then the rows' end.",
            1,
            385,
            is_var=True,
            any_size=True,
        ),
        "local_heads": derived_axis("The heads this rank owns.", "heads // tp_size"),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the group: vLLM's DCP group, which is its TP group.",
            8,
            1,
            2,
            4,
            default=8,
            param_name="tp_size",
        ),
        "base_e": attr(
            "Whether lse is a natural log-sum-exp (vLLM's AITER MLA decode's); else base 2.",
            True,
            False,
            default=True,
            param_name="base_e",
            abbrev="base_e",
        ),
    },
    constraints=("heads % tp_size == 0", "n_seqs <= n_tokens", "n_bounds == n_seqs + 1"),
    inputs={
        "partials": TensorSpec(
            description="This rank's attention output of every head over its own KV shard: the rows of the "
            "attention's output buffer, whose heads past the layer's are padding.",
            shape=("n_tokens", "heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "lse": TensorSpec(
            description="Each row's and head's log-sum-exp over this rank's KV shard, its rows as partials'.",
            shape=("n_tokens", "heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
        ),
        "seq_lens": TensorSpec(
            description="Each sequence's key count on this rank's KV shard; 0: none (vLLM's MLA attention passes "
            "them at every decode step).",
            shape=("n_seqs",),
            dtype=_INT32,
            # any key count; the merge reads only whether it is 0, so the drawn ones are 0 to 3
            distribution=DrawnIntRangeDistribution(lo=0, hi=2**31 - 1, draw_lo=0, draw_hi=3),
        ),
        "query_start_loc": TensorSpec(
            description="Each sequence's first row, then the end of the step's rows; a sequence may have none "
            "(a graph's padding request).",
            shape=("n_bounds",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=0, total="n_tokens"),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's heads of the merge.",
            shape=("n_tokens", "local_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="partials"),
            # the merge in float32, rounded once; a kernel's exp and its reciprocal of the weights' sum an ulp off
            # land a bf16 output an ulp away at most, past 45 dB; a missing or doubled rank is under 20
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        )
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: the LSE (and the latent) the first heads' rows of the AITER MLA decode's buffers of 128
            "strided_rows": LayoutVariant(
                layouts={"partials": StridedRows(), "lse": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    # bitwise: every sum is in rank order
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3VllmDcpCombineReference(),
    baseline=KimiK3VllmDcpCombineBaseline(),
)

CONTRACTS = (KIMI_K3_VLLM_DCP_COMBINE,)
