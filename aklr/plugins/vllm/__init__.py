# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's plugin for vLLM. vLLM calls register in each of its processes, before it builds a model, through
the entry point vllm.general_plugins.
"""

from aklr.plugins.aiter import enable_aiter_provider
from aklr.plugins.vllm import custom_ops, models, pluggable_layers


def register() -> None:
    """Has AKLR serve the aiter functions vLLM calls, then registers custom_ops/, pluggable_layers/ and
    models/. AKLR_PLUGIN_VLLM=0 leaves those three out; the aiter functions are still served.
    """
    enable_aiter_provider("aklr vLLM plugin")
    custom_ops.register()
    pluggable_layers.register()
    models.register()
