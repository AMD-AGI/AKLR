# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance

# Where vLLM's layers are built: their own weights are replaced by a call's at once, so they take no GPU
# memory. A server's worker also builds what it does not place on a device on the CPU.
HOST = torch.device("cpu")


class VocabParallelEmbeddingBaseline(DistBaseline):
    """vLLM's VocabParallelEmbedding.forward on a layer of vLLM's built with UnquantizedEmbeddingMethod for
    the call's sizes and settings in vLLM's TP group of the ranks (TP disabled where tp_size is 1), holding
    the call's weight: on ROCm, vLLM's compiled mask of the ids, its embedding, and its TP all-reduce.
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
            with HOST, set_current_vllm_config(cls.config):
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
        input_: torch.Tensor,
        tp_size: int,
        num_embeddings: int,
        org_vocab_size: int,
        padding_size: int,
        reduce_results: bool,
        embedding_dim: int,
        params_dtype: torch.dtype,
        quant_method: str,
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
            from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

            key = (
                num_embeddings,
                org_vocab_size,
                padding_size,
                embedding_dim,
                params_dtype,
                tp_size,
                reduce_results,
            )
            layers = type(self).layers
            if key not in layers:
                with HOST, set_current_vllm_config(type(self).config):
                    layers[key] = VocabParallelEmbedding(
                        num_embeddings,
                        embedding_dim,
                        params_dtype=params_dtype,
                        org_num_embeddings=org_vocab_size,
                        padding_size=padding_size,
                        disable_tp=tp_size == 1,
                        reduce_results=reduce_results,
                    )
            layer = layers[key]
            # the layer is one for every call of its settings, the weight a call's own
            layer.weight.data = weight
            # vLLM's class's own function: where AKLR's plugin has vLLM build its subclass, not AKLR's forward
            return VocabParallelEmbedding.forward(layer, input_)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, inside the TP group's graph_capture, where vLLM's custom all-reduce registers
        the buffers a graph uses.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        with type(self).group.graph_capture(GraphCaptureContext(torch.cuda.Stream())):
            return super().profile(fn, inputs)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written on this rank: the ids, the rows read and the output written."""
        rows = inputs["input_"].numel() * inputs["embedding_dim"] * inputs["params_dtype"].itemsize
        return {"GB/s": (inputs["input_"].nbytes + 2 * rows) / ms / 1e6}
