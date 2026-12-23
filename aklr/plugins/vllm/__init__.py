# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's plugin for vLLM. vLLM calls register in each of its processes, before it builds a model, through
the entry point vllm.general_plugins.
"""

from aklr.core.platform.env import env_flag
from aklr.core.runtime import custom_ops_in_compiled_code
from aklr.plugins.aiter import enable_aiter_provider
from aklr.plugins.vllm import custom_ops, models, pluggable_layers


def register() -> None:
    """Has AKLR serve the aiter functions vLLM calls, then registers custom_ops/, pluggable_layers/ and
    models/, and adds AKLR to the key of vLLM's compile cache. AKLR_PLUGIN_VLLM=0 leaves out all but the
    aiter functions.
    """
    enable_aiter_provider("aklr vLLM plugin")
    custom_ops.register()
    pluggable_layers.register()
    models.register()
    _add_to_compile_cache_key()


def _add_to_compile_cache_key() -> None:
    """Has vLLM key the compiled models it keeps on disk by AKLR's custom ops in them too. It does not look
    at the graph: a model compiled without AKLR, or before an operator had a kernel, would be loaded after,
    and the kernel never run. Nothing with AKLR_PLUGIN=0 or AKLR_PLUGIN_VLLM=0.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm import envs  # on use: AKLR also loads without vLLM

    # what vLLM hashes for the key, each value read when a model is first compiled: the layers are made then
    envs.environment_variables["AKLR_CUSTOM_OPS"] = custom_ops_in_compiled_code
