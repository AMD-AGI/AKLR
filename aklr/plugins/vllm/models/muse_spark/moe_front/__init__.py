# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE front: the router's logits, the pooler and the top-k routing (``MuseSparkMoE.forward`` before
the experts) in one kernel in which each rank computes its share of the replicated router and pooler."""

from aklr.plugins.vllm.models.muse_spark.moe_front.api import muse_spark_moe_front

__all__ = ["muse_spark_moe_front"]
