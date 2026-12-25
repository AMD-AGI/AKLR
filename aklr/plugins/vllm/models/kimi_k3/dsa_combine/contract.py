# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode combine on vLLM 0.35 under decode context parallelism, with the value projection and the
output gate: vLLM's ``dcp_a2a_v_up_proj_lse_reduce`` (from 8 rows: every head's partial projected by W_UV, the
values all-to-all, the LSE-weighted merge) and the wrapper's ``* sigmoid(g_proj(x))``, in one launch on every rank.

It has ``ranks="tp_size"``: every rank of the DCP group (Kimi-K3.1's TP group) calls it once, with its own partials of
every head, and gets its own heads."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    BoundedCuSeqlensDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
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
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.baseline import KimiK3DsaDcpCombineVupGateBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.reference import KimiK3DsaDcpCombineVupGateReference

__all__ = ["CONTRACTS", "KIMI_K3_DSA_DCP_COMBINE_VUP_GATE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))


def _storage_facts(strided: bool) -> tuple[LayoutFact, ...]:
    # read off the part, so no caller passes and no kernel takes a layout argument
    return (LayoutFact(location="tensor_attr", name="part.is_strided_rows", expected_value=strided),)


KIMI_K3_DSA_DCP_COMBINE_VUP_GATE = OpContract(
    contract_id="kimi_k3_dsa_dcp_combine_vup_gate@1.0",
    description=(
        "Every rank r of the DCP group calls the op once, with its own part and lse of every head. For each rank s "
        "and each of rank r's heads h (r * heads_per_rank ..): v_s = bf16(part_s[t, h] @ w_uv[h]), summed in float32. "
        "l_s = rank s's lse[t, h], -inf where rank s's row t is empty (t >= query_start_loc[n_seqs], or the "
        "row's request has seq_lens 0), NaN and +inf taken as -inf. m = the "
        "maximum over s, 0 where all are -inf; w_s = exp(l_s - m) (exp2 where base_e is false) over their sum, 0 "
        "where that is NaN; a zero weight drops v_s. out[t, (h - r * heads_per_rank) * v_head_dim ..] = "
        "bf16(bf16(the sum over s, in rank order, of w_s * v_s) * sigmoid(gate[t, ..])), the sigmoid and the "
        "product in float32, as vLLM's combine rounds and then the wrapper's gate."
    ),
    op_type="dsa_combine",
    axes={
        "n_rows": axis("Rows of the decode step, the same on every rank.", 1, 336, is_var=True),
        "n_heads": axis("Heads every rank attends with: the group's.", 8, 1024),
        "kv_lora": axis("Width of a head's partial: the latent.", 64, 1024, multiple_of=64),
        "v_head_dim": axis("Width of a head's value.", 64, 256, multiple_of=64),
        "n_seqs": axis("Requests of the step (vLLM's decode metadata).", 1, 336, is_var=True),
        "heads_per_rank": derived_axis(
            "Heads a rank keeps: rank r's are r * heads_per_rank on.", "n_heads // tp_size"
        ),
        "gate_dim": derived_axis("Width of a rank's gate and output.", "n_heads // tp_size * v_head_dim"),
        "n_starts": axis("query_start_loc's entries: one more than the requests.", 1, 337, is_var=True),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the DCP group, Kimi-K3.1's TP group.", 8, 1, default=8, param_name="tp_size"
        ),
        "base_e": attr(
            "Whether the LSEs are natural logarithms (else base 2).",
            True,
            False,
            default=True,
            param_name="base_e",
            abbrev="e",
        ),
    },
    constraints=("n_heads % tp_size == 0", "n_seqs <= n_rows", "n_starts == n_seqs + 1"),
    inputs={
        "part": TensorSpec(
            description="This rank's partial latent output of every head over its shard of the KV cache.",
            shape=("n_rows", "n_heads", "kv_lora"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "lse": TensorSpec(
            description="This rank's log-sum-exp of every head's partial over its shard.",
            shape=("n_rows", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
        ),
        "w_uv": TensorSpec(
            description="W_UV of every head in DCP rank order (vLLM's W_UV_dcp), the same on every rank.",
            shape=("n_heads", "kv_lora", "v_head_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="kv_lora"),
            lifetime="weight",
            shared=True,
        ),
        "gate": TensorSpec(
            description="g_proj's output on this rank: the gate logits of its heads' values.",
            shape=("n_rows", "gate_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "seq_lens": TensorSpec(
            description="This rank's KV length of each request (0: its shard is empty).",
            shape=("n_seqs",),
            dtype=_INT32,
            # any KV length; the merge reads only whether it is 0, so the drawn ones are 0 to 3
            distribution=DrawnIntRangeDistribution(lo=0, hi=2**31 - 1, draw_lo=0, draw_hi=3),
        ),
        "query_start_loc": TensorSpec(
            description="Each request's first row, then the rows of the step's requests.",
            shape=("n_starts",),
            dtype=_INT32,
            distribution=BoundedCuSeqlensDistribution(
                total="n_rows", max_seqlen="(n_rows + n_seqs - 1) // n_seqs"
            ),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's heads merged over the group's shards, projected and gated: o_proj's input.",
            shape=("n_rows", "gate_dim"),
            dtype=_BF16,
            # v_s may be a bf16 ulp off the reference's single accumulation (a kernel's K split), its weights an
            # exp ulp: past 50 dB on N(0, 1) partials; a missing or doubled rank is under 20
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts(False)),
            # a part marked is_strided_rows: its rows, and the LSE's, any distance apart. vLLM's ROCm AITER MLA decode
            # returns the group's heads of a buffer of 128 heads' rows
            "strided_rows": LayoutVariant(
                layouts={"part": StridedRows(), "lse": StridedRows()}, detect_facts=_storage_facts(True)
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3DsaDcpCombineVupGateReference(),
    baseline=KimiK3DsaDcpCombineVupGateBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_DCP_COMBINE_VUP_GATE,)
