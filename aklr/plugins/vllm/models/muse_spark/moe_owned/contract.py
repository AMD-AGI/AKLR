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
validation which routes were written. The vLLM route does not read it: what it hands the finalize is the experts'
mask itself, the one source both ops and vLLM's expert map are made from.

The committed schemas' row counts stay apart from the MoE tail's (``moe_owned.api.committed_rows``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP4_SNR,
    DType,
    FiniteDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import DTypeSpec, TensorSpec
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
