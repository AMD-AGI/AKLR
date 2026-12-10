# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention tail under tensor parallelism: the gated o-norm, the output projection, its TP reduction
and the attention boundary in one kernel that does the reduction over peer memory."""

from aklr.plugins.vllm.models.muse_spark.attn_tail.api import muse_spark_attn_tail

__all__ = ["muse_spark_attn_tail"]
