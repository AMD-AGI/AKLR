# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A boundary between two sublayers of Muse Spark's DSpark draft (vLLM's ``MuseSparkDSparkModel``): the post-norm
of a sublayer's output, the gated residual add and the next sublayer's input norm."""

from aklr.plugins.vllm.models.muse_spark.draft_boundary.api import muse_spark_draft_boundary

__all__ = ["muse_spark_draft_boundary"]
