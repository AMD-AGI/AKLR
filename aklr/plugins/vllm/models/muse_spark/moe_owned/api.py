# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op's api. vLLM reaches it through the experts' route (``muse_spark.api._experts_apply``), which asks it before
``muse_spark_moe`` at the row counts its committed schemas serve, on an MoE without tensor parallelism. Where it
serves, the route parks vLLM's route buffer with the experts' mask and marks the buffer as holding the rank's own
routes only: ``muse_spark_moe_finalize`` reads those alone, and where that op declines, vLLM's finalize gets the
expert map made from the mask and masks the others. Where this op declines, ``muse_spark_moe`` is asked as before.
At ``rows`` 'mxfp4' (a token-sharded step whose rows the ranks gathered as MXFP4: ``muse_spark.api._pool_quantized``)
the rows' values are ``a1`` and ``a1_scale``, which ``muse_spark_moe`` does not take: where this op declines those,
vLLM's experts take them as the rows its own Ulysses step pre-quantizes.
Where the ranks hold the next rank's experts (``muse_spark._expert_replicas``) the kernel shares a step's routes
out between them: the route then calls the op through the ranks' agreement and its first call's check, and parks
the mask of the experts the rank wrote, made from the slots the op returns.
``AKLR_DISABLE=muse_spark_moe_owned@1.0`` leaves every call to ``muse_spark_moe``."""

from __future__ import annotations

import functools
import json

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.muse_spark.moe_owned.contract import MUSE_SPARK_MOE_OWNED

__all__ = ["committed_mxfp4_rows", "committed_rows", "muse_spark_moe_owned"]


@api(MUSE_SPARK_MOE_OWNED)
def muse_spark_moe_owned(
    hidden_states,
    norm_weight,
    topk_ids,
    expert_mask,
    w1,
    w1_scale,
    w2,
    w2_scale,
    routed,
    eps=1e-6,
    gain_center=1.0,
    route_slots=None,
    rows="pooled",
    a1=None,
    a1_scale=None,
): ...


@functools.cache
def _rows(kind: str) -> frozenset[int]:
    """The row counts of the committed schemas whose rows arrive as ``kind`` (the contract's ``rows``; a schema
    that leaves the attr out is at its default, 'pooled')."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_MOE_OWNED.op_package))
    schemas = [json.loads(path.read_text()) for path in paths]
    return frozenset(
        w["axes"]["n_tokens"]
        for schema in schemas
        if schema["attrs"].get("rows", "pooled") == kind
        for w in schema["workloads"]
    )


def committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve on the pooled rows themselves: the experts' route asks
    the op at no other, so a step of any other costs no dispatch. They stay apart from the MoE tail's
    (``moe_tail.committed_rows``): the tail's ranks decide together whether to serve a step, and a route buffer
    this op wrote on one rank alone would take that rank out of the decision; the route does not ask the op at a
    row count of the tail's."""
    return _rows("pooled")


def committed_mxfp4_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve on rows that arrive as MXFP4 (``rows`` 'mxfp4'): a
    token-sharded step gathers its rows that way (``muse_spark_row_quant``) at no other."""
    return _rows("mxfp4")
