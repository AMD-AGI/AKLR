# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op's api. vLLM reaches it through the pooling's route (``muse_spark.api._pool``) in a token-sharded step
whose experts ``muse_spark_moe_owned`` serves: the route runs it on the rank's own pooled rows, gathers ``packed``
and hands the experts' route its two parts (``split``). The ranks agree on its dispatcher before the first step
it runs (a rank gathers what every rank gathers): where one declines, the pooling of that size's steps is vLLM's
on every rank; a rank that declines a step after that agreement raises.
``AKLR_DISABLE=muse_spark_row_quant@1.0`` leaves every pooling to vLLM."""

from __future__ import annotations

import functools
import json

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.muse_spark.row_quant.contract import MUSE_SPARK_ROW_QUANT

__all__ = ["committed_rows", "muse_spark_row_quant", "split"]


@api(MUSE_SPARK_ROW_QUANT)
def muse_spark_row_quant(hidden_states, norm_weight, eps=1e-6, gain_center=1.0, packed=None): ...


@functools.cache
def committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve, a rank's own rows of a token-sharded step: the
    pooling's route asks the op at no other, so a step of any other costs no dispatch."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_ROW_QUANT.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def split(packed, model_dim):
    """Packed rows ([n, model_dim / 2 + model_dim / 32] bytes, the op's output or a gather of it) as the two
    tensors vLLM's experts take: the rows' fp4 pairs and their e8m0 scales, views of ``packed`` at its row stride."""
    import torch

    half = model_dim // 2
    return packed[:, :half].view(torch.float4_e2m1fn_x2), packed[:, half:].view(torch.float8_e8m0fnu)
