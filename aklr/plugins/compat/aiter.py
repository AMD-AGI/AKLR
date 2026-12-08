# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compatibility patches of aiter."""

from __future__ import annotations

import functools
from types import ModuleType

from aklr.core.compat import PatchError, PatchSkipped, register_patch

__all__ = ["keep_all_fp4_prefill_mqa_logits_kernels"]


# aiter keeps 32 compiled FP4 prefill MQA-logits kernels; SGLang's DeepSeek-V4 decode graphs capture one, and long
# prefix-reusing prefills compile more, so an evicted one is unloaded under a captured graph and its replay faults.
# SGLang's ROCm image keeps every one (docker/rocm.Dockerfile edits the file); this does it in memory, until aiter has
# it. The patch is the image's edit, on the AITER that does not have it.
@register_patch(
    "aiter.fp4_prefill_mqa_logits.keep_all_kernels",
    requires=[
        {"sglang": "0.5.23", "aiter": "@a6c759b1fc700cbe856ebc57770c549ac010ea3b"},
        {"vllm": "0.34.0", "aiter": "@a6c759b1fc700cbe856ebc57770c549ac010ea3b"},
    ],
    module="aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill",
)
def keep_all_fp4_prefill_mqa_logits_kernels(module: ModuleType) -> None:
    """``compile_pa_mqa_logits_fp4_prefill``'s bounded ``lru_cache`` made unbounded. The module calls it by its
    global name, and nothing imports it by name elsewhere, so rebinding the module's name is enough."""
    compile_kernel = getattr(module, "compile_pa_mqa_logits_fp4_prefill", None)
    cache_parameters = getattr(compile_kernel, "cache_parameters", None)
    if cache_parameters is None:
        raise PatchError(f"{module.__name__}.compile_pa_mqa_logits_fp4_prefill is not an lru_cache")
    if cache_parameters()["maxsize"] is None:
        raise PatchSkipped("compile_pa_mqa_logits_fp4_prefill already keeps every kernel")
    module.compile_pa_mqa_logits_fp4_prefill = functools.cache(compile_kernel.__wrapped__)
