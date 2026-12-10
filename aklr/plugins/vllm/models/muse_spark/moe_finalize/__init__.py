# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE finalize under expert parallelism on one rank: the post-expert norm, the router weights and the
sum over the routes (``MuseSparkTopKWeightAndReduce.apply``), reading the rank's own routes alone."""

from aklr.plugins.vllm.models.muse_spark.moe_finalize.api import muse_spark_moe_finalize

__all__ = ["muse_spark_moe_finalize"]
