# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds of Muse Spark's DSpark draft (vLLM's ``DSparkSpeculator._sample_sequential``)
on a vocabulary split over the TP ranks."""

from aklr.plugins.vllm.models.muse_spark.draft_markov.api import (
    muse_spark_draft_markov_finish,
    muse_spark_draft_markov_round,
)

__all__ = ["muse_spark_draft_markov_finish", "muse_spark_draft_markov_round"]
