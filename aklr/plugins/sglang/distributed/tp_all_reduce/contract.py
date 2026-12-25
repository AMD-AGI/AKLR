# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's all-reduce of bf16 rows, as SGLang 1.0.0 runs it on ROCm for DeepSeek-V4.1-Flash at
TP4: the attention's output projection's and the MoE's sums, 5120 wide, and the embedding's. Where its group hands a
call to its quick all-reduce (``ROCM_QUICK_REDUCE_QUANTIZATION``, the prefill sums) the rows cross in a quantized wire
format, at INT6; where it hands it to aiter's custom all-reduce (the decode sums, inside a CUDA graph) they cross as
they are, bf16.

It has ``ranks="tp_size"``: every rank of the group calls it once, on its own rows. The codec is how the rows cross
between ranks, and how the sums cross back: the quick all-reduce's regime, or ``bf16``."""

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
from aklr.plugins.sglang.distributed.tp_all_reduce.baseline import TpAllReduceBaseline
from aklr.plugins.sglang.distributed.tp_all_reduce.reference import TpAllReduceReference

__all__ = ["CONTRACTS", "TP_ALL_REDUCE"]

TP_ALL_REDUCE = OpContract(
    contract_id="tp_all_reduce@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own inp. out = the sum over ranks of "
        "inp, bitwise the same on every rank. codec 'bf16': the rows and the sums cross as they are; each rank sums "
        "its share of every row (each rank holding an equal share) over the ranks' rows in float32, in an order that "
        "is the kernel's, and rounds that sum to bf16 once; every rank's out, the share holder's included, is those "
        "sums. The other codecs compute it through a wire format of L levels a side (codec 'int8': "
        "L = 128, 'int6': L = 32, 'int4': L = 8). Each rank's rows are held as fp16 (their bf16 values rounded "
        "to nearest; they lie within fp16's range), and every 32 consecutive values of a row (32-aligned) cross "
        "as one fp16 scale s = fp16(amax / L) and the codes clamp(round(x / s), -L, L - 1) (all zero where s is "
        "0). Each rank sums its share of every row (each rank holding an equal share) over the ranks' decoded "
        "values, encodes that sum the same way, and every rank's out, the share holder's included, is the sums "
        "decoded and rounded to bf16. A codec's out is that arithmetic, not the exact sum: whatever the inputs, an "
        "element of out is within half a code of each rank's block (s / 2 for each of the tp_size ranks, s that "
        "rank's scale of the element's 32 values), plus half a code of the sum's own block, of the sum, before "
        "fp16's and bf16's roundings; the order of the share's sum, and whether it is kept in fp16 or in float32, "
        "is the kernel's. The SQNR bounds below hold on the declared inputs; rows whose sum cancels keep that "
        "absolute error against a sum of zero. At one rank nothing crosses: out = inp."
    ),
    op_type="tp_all_reduce",
    axes={
        # the kernel streams the rows' bytes whatever their count: a schema serving one count serves them all
        "n_tokens": axis("Rows of the call, the same on every rank.", 1, 65536, is_var=True, any_size=True),
        "hidden_size": axis("Width of a row.", 256, 16384, multiple_of=256),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 1, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
        "codec": attr(
            "How the rows cross between ranks: the 6-, 8- or 4-bit wire format, or as they are (bf16).",
            "int6",
            "int8",
            "int4",
            "bf16",
            default="int6",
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
                # one rank: the rows as they are
                ("tp_size == 1", SqnrBound(min_sqnr_db=60.0)),
                # the float32 sum in another order, rounded to bf16 once: past 60 dB against the reference's order;
                # partial sums rounded to bf16 on the way (a ring), about 49; a missing rank is under 10
                ("codec == 'bf16'", SqnrBound(min_sqnr_db=45.0)),
                # every rank's block and the sum's block rounded to the wire format, the sum in fp16 (SGLang's):
                # about 41 dB on N(0, 1) rows at 2, 4 and 8 ranks, about 38 with outliers; a missing rank is
                # under 10
                ("codec == 'int8'", SqnrBound(min_sqnr_db=36.0)),
                # the same with 32 levels a side: about 29.5 dB on N(0, 1) rows, about 25.7 with one value in a
                # thousand 20 times larger; a missing rank is under 10
                ("codec == 'int6'", SqnrBound(min_sqnr_db=25.0)),
                # the same with 8 levels a side: about 17.5 dB on N(0, 1) rows; a missing rank is under 9
                (None, SqnrBound(min_sqnr_db=14.0)),
            ),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=TpAllReduceReference(),
    baseline=TpAllReduceBaseline(),
)

CONTRACTS = (TP_ALL_REDUCE,)
