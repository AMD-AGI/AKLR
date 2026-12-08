# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's reduce-scatter and all-gather of Kimi-K3's prefill rows as SGLang splits a layer's
tail by rows: the layer's two partial sums, the latent MoE's routed partial (latent_size wide) and the shared
partial (hidden_size wide), reduce-scattered together, each rank's rows of the sums normalized, up-projected and
added, and the rows all-gathered back (``torch.distributed``'s ``reduce_scatter_tensor`` and
``all_gather_into_tensor`` over the TP group).

Both have ``ranks="tp_size"``: every rank of the group calls the op once, on its own rows. Rank r's share is the
rows r * n_local .. (r + 1) * n_local - 1 (n_tokens = n_local * tp_size). The codec is how a rank's rows cross to
another: ``bf16`` as they are, ``int8`` in half the bytes, every 32 consecutive values of a row (32-aligned) as one
bf16 scale s = bf16(amax / 127) and the codes clamp(round(x / s), -127, 127) (none where s is 0), ``int4`` in about
a quarter, the same with s = bf16(amax / 7) and the codes clamp(round(x / s), -7, 7), two to a byte."""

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
from aklr.plugins.sglang.models.kimi_k3.collectives.baseline import (
    KimiK3AllGatherBaseline,
    KimiK3ReduceScatterBaseline,
)
from aklr.plugins.sglang.models.kimi_k3.collectives.reference import (
    KimiK3AllGatherReference,
    KimiK3ReduceScatterReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_ALL_GATHER", "KIMI_K3_REDUCE_SCATTER"]


def _axes(**widths: str) -> dict:
    return {
        # the kernel streams the rows' bytes whatever their count: a schema serving one count serves them all
        "n_tokens": axis(
            "Rows of the call on every rank, the step's tokens.", 1, 65536, is_var=True, any_size=True
        ),
        "n_local": axis("Rows of a rank's share: n_tokens / tp_size.", 1, 65536, is_var=True, any_size=True),
        **{name: axis(text, 256, 16384, multiple_of=256) for name, text in widths.items()},
    }


def _attrs() -> dict:
    return {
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
    }


def _rows(description: str, width: str) -> TensorSpec:
    return TensorSpec(
        description=description,
        shape=("n_tokens", width),
        dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
        distribution=FiniteDistribution(),
    )


KIMI_K3_REDUCE_SCATTER = OpContract(
    contract_id="kimi_k3_reduce_scatter@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own latent and shared rows. "
        "latent_out and shared_out = rank r's share (rows r * n_local on) of the sums over ranks of latent and of "
        "shared, each in float32 in rank order, rounded to bf16 once. codec 'bf16': the rows cross between ranks as "
        "they are. codec 'int8' (or 'int4'): every other rank's rows cross in the 8-bit (or 4-bit) wire format and are "
        "decoded before the sum; rank r's own as they are."
    ),
    op_type="collectives",
    axes=_axes(latent_size="Width of a latent row.", hidden_size="Width of a shared row."),
    attrs=_attrs(),
    constraints=("n_tokens == n_local * tp_size",),
    inputs={
        "latent": _rows("This rank's latent partial: the latent MoE's routed output.", "latent_size"),
        "shared": _rows("This rank's shared partial: the shared experts' output.", "hidden_size"),
    },
    outputs={
        "latent_out": TensorSpec(
            description="This rank's rows of the latent sum.",
            shape=("n_local", "latent_size"),
            dtype=DTypeSpec(same_as_tensor="latent"),
            error_bounds=(
                # one rounding to the wire format of every other rank's rows: past 40 dB on N(0, 1) rows at eight
                # ranks; a missing or doubled rank is under 20
                ("codec == 'int8'", SqnrBound(min_sqnr_db=38.0)),
                # the same rounding with 15 levels a side: about 21 dB on N(0, 1) rows; a missing or doubled rank
                # is about 9
                ("codec == 'int4'", SqnrBound(min_sqnr_db=17.0)),
                # another order of the float32 sum, rounded once: past 60 dB; RCCL's ring, rounding each partial
                # sum to bf16, about 49
                (None, SqnrBound(min_sqnr_db=45.0)),
            ),
        ),
        "shared_out": TensorSpec(
            description="This rank's rows of the shared sum.",
            shape=("n_local", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="shared"),
            error_bounds=(
                ("codec == 'int8'", SqnrBound(min_sqnr_db=38.0)),
                ("codec == 'int4'", SqnrBound(min_sqnr_db=17.0)),
                (None, SqnrBound(min_sqnr_db=45.0)),
            ),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3ReduceScatterReference(),
    baseline=KimiK3ReduceScatterBaseline(),
)

KIMI_K3_ALL_GATHER = OpContract(
    contract_id="kimi_k3_all_gather@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own share inp of the rows. out = "
        "every rank's inp in rank order (rank r's at rows r * n_local on), bitwise the same on every rank. codec "
        "'bf16': the rows as they are. codec 'int8' (or 'int4'): every rank's rows, rank r's own included on every rank, as "
        "decoded from the 8-bit (or 4-bit) wire format."
    ),
    op_type="collectives",
    axes=_axes(hidden_size="Width of a row."),
    attrs=_attrs(),
    constraints=("n_tokens == n_local * tp_size",),
    inputs={
        "inp": TensorSpec(
            description="This rank's share of the rows.",
            shape=("n_local", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Every rank's share in rank order, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="inp"),
            error_bounds=(
                # one rounding to the wire format: past 40 dB on N(0, 1) rows; a missing or misplaced share is
                # under 20
                ("codec == 'int8'", SqnrBound(min_sqnr_db=38.0)),
                # the same with 15 levels a side: about 20 dB on N(0, 1) rows
                ("codec == 'int4'", SqnrBound(min_sqnr_db=17.0)),
                # the rows as they are
                (None, SqnrBound(min_sqnr_db=60.0)),
            ),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3AllGatherReference(),
    baseline=KimiK3AllGatherBaseline(),
)

CONTRACTS = (KIMI_K3_REDUCE_SCATTER, KIMI_K3_ALL_GATHER)
