# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE block under expert parallelism, from a layer's normalized hidden rows to its MoE output
(``MuseSparkMoE.forward``): the router, the pooler, the top-k, the pre-expert norm, the rank's MXFP4 experts, the
finalize, the all-reduce of the pooled rows and the unpooler in one kernel that shares the ranks' parts over peer
memory."""

from aklr.plugins.vllm.models.muse_spark.moe_block.api import muse_spark_moe_block

__all__ = ["muse_spark_moe_block"]
