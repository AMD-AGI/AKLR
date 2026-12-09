# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import gc
import weakref
from types import ModuleType

import pytest

from aklr.plugins.compat.aiter import keep_all_fp4_prefill_mqa_logits_kernels, keep_fp4_prefill_kernels_as


class Kernel:
    pass


def fp4_prefill(maxsize: int | None) -> ModuleType:
    """A module as aiter's FP4 prefill MQA-logits one caches its compiled kernels, ``maxsize`` of them."""
    module = ModuleType("pa_mqa_logits_fp4_prefill")
    module.compile_pa_mqa_logits_fp4_prefill = functools.lru_cache(maxsize=maxsize)(lambda shape: Kernel())
    return module


def test_the_patch_keeps_every_kernel_and_the_ones_compiled_before_it():
    module = fp4_prefill(32)
    before = weakref.ref(module.compile_pa_mqa_logits_fp4_prefill(1))
    keep_all_fp4_prefill_mqa_logits_kernels(module)
    gc.collect()
    assert before() is not None
    assert module.compile_pa_mqa_logits_fp4_prefill.cache_parameters()["maxsize"] is None


@pytest.mark.parametrize(("original", "kept"), [(None, None), (32, 32)], ids=["unbounded", "bounded"])
def test_a_copy_of_the_module_keeps_its_kernels_as_aiters_module_does(original, kept):
    copy = fp4_prefill(32)
    keep_fp4_prefill_kernels_as(copy, fp4_prefill(original))
    assert copy.compile_pa_mqa_logits_fp4_prefill.cache_parameters()["maxsize"] == kept
