# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The reduce-scatter's and all-gather's api. Their kernels wait inside themselves on every other rank of the group,
so every rank must call them at the same point with the same shapes and codec, and must take the dispatcher's
verdict alike: the caller (SGLang's row split of Kimi-K3's layer tail) agrees it over the TP group, sets the group up
through the serving kernel's ``runtime.setup`` before that kernel's first call, and watches its FAILED word after
every step. The kernels of the two contracts are apart (each its own build, peer buffer and launch counters)."""

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.models.kimi_k3.collectives.contract import KIMI_K3_ALL_GATHER, KIMI_K3_REDUCE_SCATTER

__all__ = ["kimi_k3_all_gather", "kimi_k3_reduce_scatter"]


@api(KIMI_K3_REDUCE_SCATTER)
def kimi_k3_reduce_scatter(latent, shared, latent_out, shared_out, tp_size=8, codec="bf16"): ...


@api(KIMI_K3_ALL_GATHER)
def kimi_k3_all_gather(inp, out, tp_size=8, codec="bf16"): ...
