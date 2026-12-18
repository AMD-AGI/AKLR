# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MXFP4 experts on one expert-parallel rank, writing only the routes the rank owns.

``muse_spark_moe`` writes every route of vLLM's per-route buffer, zeros for the routes to the other ranks' experts:
at a prefill step's 8192 rows that is 7/8 of a 512 MiB buffer the rank writes and vLLM's finalize then reads back.
This op computes what ``muse_spark_moe`` computes into the rank's own routes of vLLM's buffer and leaves the others
as the buffer holds them. A finalize that takes the experts' mask reads the rank's routes alone
(``muse_spark_moe_finalize``; vLLM's own, given the expert map, masks the others before it reads them, as for its
Triton experts, which leave those routes unwritten too).

``route_slots``, each route's local expert slot (-1 for another rank's expert), tells a caller of the op and its
validation which routes were written. Without replicas the vLLM route does not read it: what it hands the finalize
is the experts' mask itself, the one source both ops and vLLM's expert map are made from.

The contract states the op as validation runs it, each rank with its own experts alone. Where the ranks hold the
next rank's experts beside ``w1`` (``muse_spark._expert_replicas``, a route with no contract), the committed kernel
shares a step's routes out by whole experts between a rank and the rank before it: a rank then leaves some routes
to its own experts unwritten (-1) and writes some to the next rank's, whose slots are past the rank's own (32 and
up). The vLLM route reads ``route_slots`` there, for the mask of the experts the rank wrote, which it hands the
finalize; and at a row count's first step the ranks check that every route is written by exactly one of them.

With ``rows`` 'mxfp4' the rows arrive already normalized and rounded to MXFP4, ``a1`` and ``a1_scale``:
``muse_spark_row_quant``'s packed rows, which a token-sharded step gathers in place of the pooled rows themselves,
or the rows vLLM's own Ulysses step pre-quantizes. The op then starts at the experts: ``hidden_states`` names the
rows' shape and dtype as vLLM's placeholder does, and neither its values nor the norm's operands are read.

The committed schemas' row counts stay apart from the MoE tail's (``moe_owned.api.committed_rows``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP4_SNR,
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import DTypeSpec, TensorSpec, attr
from aklr.plugins.vllm.models.muse_spark.contract import MUSE_SPARK_MOE
from aklr.plugins.vllm.models.muse_spark.moe_owned.baseline import MuseSparkMoeOwnedBaseline
from aklr.plugins.vllm.models.muse_spark.moe_owned.reference import MuseSparkMoeOwnedReference

__all__ = ["CONTRACTS", "MUSE_SPARK_MOE_OWNED"]

_INPUTS = dict(MUSE_SPARK_MOE.inputs)
_SCALARS = {name: _INPUTS.pop(name) for name in ("eps", "gain_center")}

MUSE_SPARK_MOE_OWNED = OpContract(
    contract_id="muse_spark_moe_owned@1.0",
    description=(
        "muse_spark_moe's experts into vLLM's per-route buffer, the rank's own routes only: each route to an "
        "expert expert_mask gives this rank gets down(silu(gate(x)) * up(x)) of its MXFP4 weights on its row's "
        "pre-expert RMSNorm, unweighted, as muse_spark_moe writes it; the routes to the other ranks' experts keep "
        "what routed held, bit for bit, and are not read. route_slots gives each route's slot in w1 (-1 off this "
        "rank): the routes written."
    ),
    op_type="moe_owned",
    axes=MUSE_SPARK_MOE.axes,
    constraints=MUSE_SPARK_MOE.constraints,
    attrs={
        "rows": attr(
            "What the rows arrive as: 'pooled', hidden_states' values, which the op normalizes and rounds to "
            "MXFP4; 'mxfp4', a1 and a1_scale, normalized and rounded already, and hidden_states' values, "
            "norm_weight, eps and gain_center are not read.",
            "pooled",
            "mxfp4",
            default="pooled",
            param_name="rows",
            optional=True,
        ),
    },
    inputs={
        **_INPUTS,
        "routed": TensorSpec(
            description="vLLM's per-route buffer, unweighted: the rank's own routes are written, the others kept; "
            "none of its values is read.",
            shape=("n_tokens", "topk", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states"),
            # The op reads none of routed's values: it overwrites the rank's own routes and leaves the others, so
            # what the buffer holds (vLLM's workspace: zeros, values of either sign, an earlier layer's routes)
            # does not matter to it. Drawn N(0, 1): the check takes the kept routes bit for bit and the owned ones
            # alone under the bound, so a route written by mistake shows.
            distribution=FiniteDistribution(),
            mutable=True,
            # over the owned routes (the reference's check): their MXFP4 activations, as fused_moe's
            error_bounds=MOE_MXFP4_SNR,
        ),
        **_SCALARS,
        "a1": TensorSpec(
            description="Each row's pre-expert RMSNorm rounded to MXFP4, the experts' input as aiter rounds it: "
            "its fp4 values (muse_spark_row_quant's rows, or vLLM's pre-quantized ones).",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT4_E2M1,)),
            present_when="rows == 'mxfp4'",
            distribution=FiniteDistribution(),
        ),
        "a1_scale": TensorSpec(
            description="Per 1 x 32 block of a1.",
            shape=("n_tokens", "model_blocks"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E8M0,)),
            present_when="rows == 'mxfp4'",
            # a normalized row's values are about its gain: the largest of 32 at a scale of 1/8 to 1
            distribution=LogUniformDistribution(log2_lo=-4, log2_hi=1),
        ),
    },
    outputs={
        "route_slots": TensorSpec(
            description="Each route's expert as a slot of w1 (its rank in expert_mask), -1 for another rank's.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        )
    },
    layout_variants=MUSE_SPARK_MOE.layout_variants,
    compare=MUSE_SPARK_MOE.compare,
    reference=MuseSparkMoeOwnedReference(),
    baseline=MuseSparkMoeOwnedBaseline(),
)

CONTRACTS = (MUSE_SPARK_MOE_OWNED,)
