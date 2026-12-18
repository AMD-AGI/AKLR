# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the vLLM plugin's tests share. Each test module skips itself where vLLM is not installed, so vLLM is
imported here inside the fixtures only.
"""

import pytest

from aklr.plugins.vllm import custom_ops, models, pluggable_layers


@pytest.fixture(autouse=True)
def vllm_as_it_was():
    """After the test vLLM's registries hold what they held before it: what a test registers is gone. So is
    what a test declares; what the plugin's own directories declare stays, as they are imported once.
    """
    from vllm import ModelRegistry
    from vllm.model_executor.custom_op import op_registry_oot

    declared = [(module, list(module._declared)) for module in (custom_ops, pluggable_layers, models)]
    classes, architectures = dict(op_registry_oot), dict(ModelRegistry.models)
    yield
    op_registry_oot.clear()
    op_registry_oot.update(classes)
    ModelRegistry.models.clear()
    ModelRegistry.models.update(architectures)
    for module, its in declared:
        module._declared[:] = [one for one in module._declared if one in its or _of_the_plugin(one)]


def _of_the_plugin(declaration) -> bool:
    """Whether a declaration is one of a directory of the plugin, and not of a test."""
    return declaration.cls.__module__.startswith("aklr.plugins.vllm.")


@pytest.fixture
def vllm_config():
    """A vLLM config left as it is, set as the current one: vLLM reads it where it builds a class of its
    own. Its compilation settings are those of the first config a process sets, which vLLM keeps.
    """
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()) as config:
        yield config


@pytest.fixture
def one_gpu(vllm_config, tmp_path):
    """vLLM's group of a model's GPUs, of this process alone, which a linear layer asks its place in."""
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"file://{tmp_path / 'store'}",  # torch.distributed's, a file for one process
        local_rank=0,
        backend=current_platform.dist_backend,
    )
    initialize_model_parallel(1, 1)
    yield
    cleanup_dist_env_and_memory()
