# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The all-reduce's api. Its kernel waits inside itself on every other rank of the group, so every rank must call it
at the same point with the same shape and codec, and must take the dispatcher's verdict alike: the caller (Kimi-K3's
prefill all-reduce entry, ``kimi_k3/prefill_ar.py``) agrees it over the TP group, sets the group up through the
serving kernel's ``runtime.setup`` before that kernel's first call, and watches its FAILED word after every step, as
the latent-MoE tail's route does."""

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.all_reduce.contract import KIMI_K3_ALL_REDUCE

__all__ = ["kimi_k3_all_reduce"]


@api(KIMI_K3_ALL_REDUCE)
def kimi_k3_all_reduce(inp, tp_size=8, codec="bf16", out=None): ...
