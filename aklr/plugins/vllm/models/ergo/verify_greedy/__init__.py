# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's argmax of Ergo's greedy verify steps (vLLM's ``GPUModelRunner.sample``) on a
vocabulary split over the TP ranks."""

from aklr.plugins.vllm.models.ergo.verify_greedy.api import ergo_verify_best

__all__ = ["ergo_verify_best"]
