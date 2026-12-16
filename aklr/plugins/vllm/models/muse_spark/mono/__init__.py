# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's monokernel on vLLM (vLLM's ``models/muse_spark/amd/mono``, ``--monokernel``): its FlyDSL kernels as
a copy here (``kernels/``, ``VENDORED.md``), which vLLM's own host side launches."""

from aklr.plugins.vllm.models.muse_spark.mono import api

__all__ = ["api"]
