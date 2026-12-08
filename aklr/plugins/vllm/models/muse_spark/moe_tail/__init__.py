# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE tail under expert parallelism: the post-expert norm and weighted sum of each rank's routes, the
all-reduce of the pooled rows and the unpooler (``MuseSparkMoE.forward`` after the experts) in one kernel that does
the reduction over peer memory."""

from aklr.plugins.vllm.models.muse_spark.moe_tail.api import muse_spark_moe_tail

__all__ = ["muse_spark_moe_tail"]
