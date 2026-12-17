# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4.1 DSpark speculators of this process, for the step-prep routes whose callee does not get the
speculator: the model's ``combine_hidden_states`` writes into the speculator's hidden-state rows,
``prepare_dflash_inputs`` learns which of the speculator's KV cache groups a call is for, a metadata builder which
draft or target group it builds, and the target's routes that the process drafts with DSpark. vLLM sets each
speculator's attention up once (``set_attn``, after loading its model and before any capture or step), which records
it here; a speculator of another draft model is never returned."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["draft_speculators", "speculator"]

# every DFlash-family speculator vLLM set the attention of, while it lives
_SPECULATORS: weakref.WeakSet = weakref.WeakSet()
# vLLM's DSpark draft of DeepSeek-V4.1 on ROCm (the class itself, not a subclass)
_DRAFT = ("vllm.models.deepseek_v41.amd.dspark", "DSparkDeepseekV4ForCausalLM")


def draft_speculators() -> list[Any]:
    """The recorded speculators whose draft model is DeepSeek-V4.1's DSpark draft on ROCm."""
    drafts = []
    for spec in list(_SPECULATORS):
        model = type(getattr(spec, "model", None))
        if (model.__module__, model.__qualname__) == _DRAFT:
            drafts.append(spec)
    return drafts


def speculator(found: Callable[[Any], bool]) -> Any:
    """The DeepSeek-V4.1 DSpark speculator ``found`` holds for, or None."""
    return next((spec for spec in draft_speculators() if found(spec)), None)


@vllm_route(
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.initialize_kv_cache",
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.set_attn",
    versions=("0.35.0",),
)
def _set_attn(
    self,
    model_state,
    kv_cache_config,
    block_tables,
    target_input_buffers,
    target_attn_groups,
    kernel_block_sizes,
):
    """vLLM's set_attn, the speculator recorded."""
    _SPECULATORS.add(self)
    return original(_set_attn)(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes,
    )
