# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs on ROCm for the same rows with its own kernels, eagerly, on Ergo's AMD path: ``rms_norm`` of the
states (``hidden_norm``), the stacked K / V projection (``F.linear``: hipBLASLt), and amd_kernels'
``kv_norm_rope_insert_multilayer`` (route ``ergo_draft_context_store``: every layer's K norm, RoPE and the
inserts in one launch). Three launches."""

import torch
import torch.nn.functional as F

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.ergo.draft_context_kv.reference import LAYERS

__all__ = ["ErgoDraftContextKvBaseline"]


class ErgoDraftContextKvBaseline(OpBaseline):
    def baseline(
        self, *, states, norm_weight, kv_weight, k_norm_weight, cos_sin_cache, positions, slot_mapping, eps=1e-12,
        **caches,
    ):  # fmt: skip
        """vLLM's launches for these rows."""
        from amd_kernels.attention import kv_norm_rope_insert_multilayer
        from vllm import _custom_ops as ops

        normed = torch.empty_like(states)
        ops.rms_norm(normed, states, norm_weight, eps)
        kv = F.linear(normed, kv_weight)
        names = [f"kv_cache{layer}" for layer in range(LAYERS)]
        kv_norm_rope_insert_multilayer(
            kv, positions, k_norm_weight, cos_sin_cache, [caches[name] for name in names],
            [slot_mapping] * LAYERS, None, None, eps,
        )  # fmt: skip
        return {}
