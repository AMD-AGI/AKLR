# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA attention metadata of a speculative-decode step, staged for the full CUDA graph (vLLM's
``GDNAttentionMetadataBuilder.build`` as ``models/kimi_k3/amd/kda_metadata.py`` calls it)."""

from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta.api import kimi_k3_kda_spec_meta

__all__ = ["kimi_k3_kda_spec_meta"]
