# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance


class Mixer2RMSNormGatedBaseline(DistBaseline):
    """vLLM's Mixer2RMSNormGated.forward on a layer of vLLM's built for the call in vLLM's TP group of the
    ranks under a default config, holding the call's weight: forward_hip where the config enables
    mixer2_gated_rms_norm, else forward_native.
    """

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks
    config: ClassVar[Any] = None  # the VllmConfig the layers are built under
    layers: ClassVar[dict[tuple[Any, ...], Any]] = {}

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state

            ranks = dist.get_world_size()
            cls.config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
            with set_current_vllm_config(cls.config):
                parallel_state.init_distributed_environment(
                    ranks, dist.get_rank(), local_rank=torch.cuda.current_device()
                )
                parallel_state.initialize_model_parallel(ranks)
            cls.group = parallel_state.get_tp_group()

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state

        cls.layers.clear()
        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = cls.config = None

    def run(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        tp_size: int,
        n_groups: int,
        group_size: int,
        variance_epsilon: float,
        use_rms_norm: bool,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.layers.mamba.mamba_mixer2 import Mixer2RMSNormGated

            key = (x.shape[1] * tp_size, n_groups, use_rms_norm, variance_epsilon)
            layers = type(self).layers
            if key not in layers:
                with set_current_vllm_config(type(self).config):
                    layers[key] = Mixer2RMSNormGated(key[0], n_groups, use_rms_norm, eps=variance_epsilon)
            layer = layers[key]
            if weight is not None:
                layer.weight.data = weight
            # vLLM's class's own function: where AKLR's plugin has vLLM build its subclass, not AKLR's forward
            return Mixer2RMSNormGated.forward(layer, x, gate)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, inside the TP group's graph_capture, where vLLM's custom all-reduce registers
        the buffers a graph uses.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        with type(self).group.graph_capture(GraphCaptureContext(torch.cuda.Stream())):
            return super().profile(fn, inputs)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written on this rank: x, gate, the weight and out."""
        moved = 3 * inputs["x"].nbytes + (0 if inputs["weight"] is None else inputs["weight"].nbytes)
        return {"GB/s": moved / ms / 1e6}
