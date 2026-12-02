# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention tail's api."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.muse_spark.attn_tail.contract import MUSE_SPARK_ATTN_TAIL

__all__ = ["muse_spark_attn_tail"]


@api(MUSE_SPARK_ATTN_TAIL)
def muse_spark_attn_tail(
    attn,
    gate,
    o_weight,
    stream,
    alpha,
    beta,
    norm_weight,
    tp_size=8,
    o_eps=1e-5,
    post_eps=1e-8,
    pre_eps=1e-5,
    gain_center=1.0,
    ffn_in=None,
    new_stream=None,
    *,
    storage="row_major",
): ...
