# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's own modules of the DeepSeek-V4.1 vision tower and aligner, built for the blocks' baselines."""

import functools
import os
import tempfile
from types import SimpleNamespace
from typing import Any

import torch


@functools.cache
def vllm_vision_module(class_name: str, config_items: tuple[tuple[str, Any], ...]) -> Any:
    """A module of vLLM's class_name in vllm.models.deepseek_v4.common.vision, built from a config of
    config_items as one GPU of a server builds it, then cast to bfloat16 on the default device as vLLM casts
    the tower. It is vLLM's class also where AKLR's plugin has vLLM build AKLR's in a model.

    It is built under a default config. Its linear layers ask which GPU of the model's the process is:
    where there is no group, one of a single GPU is set up, so nothing is split.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.models.deepseek_v4.common import vision
    from vllm.platforms import current_platform

    with set_current_vllm_config(VllmConfig()):
        try:
            parallel_state.get_tp_group()
        except AssertionError:  # vLLM's way of telling there is no group
            handle, store = tempfile.mkstemp()  # the group's store: a file, for one process
            os.close(handle)
            parallel_state.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{store}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            parallel_state.initialize_model_parallel(1, 1)
        module = getattr(vision, class_name)(SimpleNamespace(**dict(config_items)))
    return module.to(dtype=torch.bfloat16, device=torch.get_default_device())
