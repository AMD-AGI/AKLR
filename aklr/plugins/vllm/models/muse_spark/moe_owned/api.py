# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op's api. vLLM reaches it through the experts' route (``muse_spark.api._experts_apply``), which asks it before
``muse_spark_moe`` at the row counts its committed schemas serve, on an MoE without tensor parallelism. Where it
serves, the route parks vLLM's route buffer with the experts' mask and marks the buffer as holding the rank's own
routes only: ``muse_spark_moe_finalize`` reads those alone, and where that op declines, vLLM's finalize gets the
expert map made from the mask and masks the others. Where this op declines, ``muse_spark_moe`` is asked as before.
``AKLR_DISABLE=muse_spark_moe_owned@1.0`` leaves every call to ``muse_spark_moe``."""

from __future__ import annotations

import functools
import json

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.muse_spark.moe_owned.contract import MUSE_SPARK_MOE_OWNED

__all__ = ["committed_rows", "muse_spark_moe_owned"]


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
): ...


@functools.cache
def committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: the experts' route asks the op at no other, so a step
    of any other costs no dispatch. They stay apart from the MoE tail's (``moe_tail.committed_rows``): the tail's
    ranks decide together whether to serve a step, and a route buffer this op wrote on one rank alone would take
    that rank out of the decision; the route does not ask the op at a row count of the tail's."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_MOE_OWNED.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )
