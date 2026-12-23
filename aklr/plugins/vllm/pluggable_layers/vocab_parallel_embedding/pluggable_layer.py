# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.vocab_parallel_embedding import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding", version="==0.35.0"
)
class AklrVocabParallelEmbedding(VocabParallelEmbedding):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's VocabParallelEmbedding with its forward served by AKLR: the kernel picked for a call, else
    vLLM's own, on every rank of its TP group alike.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # by the operator's names: a torch custom op may pass the optional inputs by name
        def original(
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
            return VocabParallelEmbedding.forward(self, input_)

        self._dispatch = dispatcher(operator.VocabParallelEmbedding, fallback=original)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        # a quantized layer has no weight: None, which the operator does not take
        return self._dispatch(
            input_,
            self.tp_size,
            self.num_embeddings,
            self.org_vocab_size,
            self.padding_size,
            self.reduce_results,
            self.embedding_dim,
            self.params_dtype,
            self.quant_method.__class__.__name__,
            getattr(self, "weight", None),
        )
