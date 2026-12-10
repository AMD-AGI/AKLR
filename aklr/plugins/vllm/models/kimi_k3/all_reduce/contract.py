# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's all-reduce of Kimi-K3's rows as vLLM serves it on ROCm (``CudaCommunicator.all_reduce``,
``vllm/distributed/device_communicators/cuda_communicator.py``): a prefill step's attention and MoE outputs, 7168 wide,
and its latent MoE's routed partial, 3584 wide. vLLM sends the first to RCCL past aiter's custom all-reduce's 64 MB and
the second to aiter's two-stage kernel.

It has ``ranks="tp_size"``, as ``kimi_k3_latent_moe_tail``: every rank of the group calls it once, on its own rows.
The codec is how a rank's rows cross to another: ``bf16`` as they are, ``int8`` in about half the bytes, ``int4``
in about a quarter."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.all_reduce.baseline import KimiK3AllReduceBaseline
from aklr.plugins.vllm.models.kimi_k3.all_reduce.reference import KimiK3AllReduceReference

__all__ = ["CONTRACTS", "KIMI_K3_ALL_REDUCE"]

KIMI_K3_ALL_REDUCE = OpContract(
    contract_id="kimi_k3_all_reduce@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own inp. out = the sum over ranks of "
        "inp, in float32 in rank order, rounded to bf16 once, bitwise the same on every rank. codec 'bf16': the rows "
        "cross between ranks as they are. codec 'int8': they cross in an 8-bit wire format, twice: every 32 "
        "consecutive values of a row (32-aligned) as one bf16 scale s = bf16(amax / 127) and the codes "
        "clamp(round(x / s), -127, 127) (none where s is 0); rank r sums its share of every row (each rank holding "
        "an equal share) over the ranks, its own share as it is and every other rank's decoded, encodes the float32 "
        "sum, and every rank's out, rank r's own included, is that sum decoded and rounded to bf16. codec 'int4': as "
        "'int8' with s = bf16(amax / 7) and the codes clamp(round(x / s), -7, 7), two to a byte. A codec's out is "
        "that arithmetic, not the exact sum: whatever the inputs, an element of out is within half a code of each "
        "rank's block that crossed encoded (s / 2 for each of the tp_size - 1 ranks other than its share's holder, s "
        "that rank's scale of the element's 32 values), plus half a code of the sum's own block (s' / 2), of the "
        "float32 sum, before bf16's rounding. The SQNR bounds below hold on the declared inputs; rows whose sum "
        "cancels (one rank's values the negative of another's) keep that absolute error against a sum of zero."
    ),
    op_type="all_reduce",
    axes={
        # the kernel streams the rows' bytes whatever their count: a schema serving one count serves them all
        "n_tokens": axis("Rows of the call, the same on every rank.", 1, 65536, is_var=True, any_size=True),
        "hidden_size": axis("Width of a row.", 256, 16384, multiple_of=256),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
        "codec": attr(
            "How a rank's rows cross to another: as they are, or in the 8-bit or the 4-bit wire format.",
            "bf16",
            "int8",
            "int4",
            default="bf16",
            param_name="codec",
        ),
    },
    inputs={
        "inp": TensorSpec(
            description="This rank's rows.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The sum over ranks, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="inp"),
            error_bounds=(
                # two roundings to the wire format (each rank's share, the sum): about 42 dB on N(0, 1) rows at
                # eight ranks; a missing or doubled rank is under 20
                ("codec == 'int8'", SqnrBound(min_sqnr_db=38.0)),
                # the same two roundings with 15 levels a side: about 17.5 dB on N(0, 1) rows, about 16 with
                # outliers; a missing or doubled rank is about 9
                ("codec == 'int4'", SqnrBound(min_sqnr_db=14.0)),
                # another order of the float32 sum, rounded once: past 60 dB; RCCL's ring, rounding each partial
                # sum to bf16, about 49
                (None, SqnrBound(min_sqnr_db=45.0)),
            ),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3AllReduceReference(),
    baseline=KimiK3AllReduceBaseline(),
)

CONTRACTS = (KIMI_K3_ALL_REDUCE,)
