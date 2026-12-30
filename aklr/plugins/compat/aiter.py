# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compatibility patches of aiter."""

from __future__ import annotations

import functools
from types import ModuleType

from aklr.core.compat import PatchError, PatchSkipped, register_patch

__all__ = ["keep_all_fp4_prefill_mqa_logits_kernels", "keep_fp4_prefill_kernels_as"]

_COMPILE = "compile_pa_mqa_logits_fp4_prefill"


# aiter keeps 32 compiled FP4 prefill MQA-logits kernels; SGLang's DeepSeek-V4 decode graphs capture one, and long
# prefix-reusing prefills compile more, so an evicted one is unloaded under a captured graph and its replay faults.
# SGLang's ROCm image keeps every one (docker/rocm.Dockerfile edits the file); this does it in memory, until aiter has
# it. The patch is the image's edit, on the AITER that does not have it (a6c759b1, 1bba3f6f and 42154d8e still bound
# the cache at 32): under SGLang 0.5.23, the image's pre-release of it (0.5.23.dev20261120) or 1.0.0, and vLLM 0.34.0,
# 0.35.0 or 0.36.0.
@register_patch(
    "aiter.fp4_prefill_mqa_logits.keep_all_kernels",
    requires=[
        {"sglang": ["0.5.23", "0.5.23.dev20261120"], "aiter": "@a6c759b1fc700cbe856ebc57770c549ac010ea3b"},
        {"vllm": "0.34.0", "aiter": "@a6c759b1fc700cbe856ebc57770c549ac010ea3b"},
        {"sglang": "1.0.0", "aiter": "@1bba3f6fa03caf95ebc0001ecc570151de82b412"},
        {"vllm": "0.35.0", "aiter": "@1bba3f6fa03caf95ebc0001ecc570151de82b412"},
        {"sglang": "1.0.0", "aiter": "@42154d8ee0a79aebe95ca621e9dbeac515eb36d5"},
        {"vllm": "0.36.0", "aiter": "@42154d8ee0a79aebe95ca621e9dbeac515eb36d5"},
    ],
    module="aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill",
)
def keep_all_fp4_prefill_mqa_logits_kernels(module: ModuleType) -> None:
    """``compile_pa_mqa_logits_fp4_prefill``'s bounded ``lru_cache`` made unbounded. The module calls it by its
    global name, and nothing imports it by name elsewhere, so rebinding the module's name is enough. The kernels
    the bounded cache already holds stay loaded: a captured graph may run one."""
    compile_kernel = getattr(module, _COMPILE, None)
    cache_parameters = getattr(compile_kernel, "cache_parameters", None)
    if cache_parameters is None:
        raise PatchError(f"{module.__name__}.{_COMPILE} is not an lru_cache")
    if cache_parameters()["maxsize"] is None:
        raise PatchSkipped(f"{_COMPILE} already keeps every kernel")
    unbounded = functools.cache(compile_kernel.__wrapped__)
    unbounded.bounded_cache = compile_kernel
    setattr(module, _COMPILE, unbounded)


def keep_fp4_prefill_kernels_as(copy: ModuleType, original: ModuleType) -> None:
    """``copy``, a module executed from the source of aiter's FP4 prefill MQA-logits one (the DeepSeek-V4.1 prefill
    glue's), keeping its compiled kernels as ``original``, aiter's module, does: every one if the patch above
    applied there (or aiter keeps every one itself), else as its own source says."""
    if (
        getattr(getattr(original, _COMPILE, None), "cache_parameters", lambda: {"maxsize": 0})()["maxsize"]
        is None
    ):
        try:
            keep_all_fp4_prefill_mqa_logits_kernels(copy)
        except PatchSkipped:
            pass
