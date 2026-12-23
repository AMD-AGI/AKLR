# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload
from aklr.plugins.vllm.pluggable_layers.vocab_parallel_embedding.reference import layer_rank

# drawn as the focus models initialize their tables (initializer_range in their config.json)
WEIGHT_STD = 0.02


class VocabParallelEmbeddingInitializer(Initializer):
    """input_ as ids drawn uniformly from the layer's num_embeddings, base and added, the same on every
    rank; this rank's rows of the table as N(0, WEIGHT_STD), drawn from a generator of its own, seeded by
    seed and the layer's rank, so no rank draws the whole table. In the workload's dtypes, the scalars as
    the workload has them, for a workload fixed in full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces or not all(isinstance(value, FixedValue) for value in workload.axes.values()):
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        ids_value, weight_value = workload.inputs["input_"], workload.inputs["weight"]
        assert isinstance(ids_value, TensorValue) and ids_value.dtype is not None  # the definition's dtypes
        assert isinstance(weight_value, TensorValue)
        device = torch.get_default_device()
        ids_generator = torch.Generator(device=device).manual_seed(seed)
        input_ = torch.randint(
            scalars["num_embeddings"], (sizes["t"],), generator=ids_generator, dtype=ids_value.dtype
        )
        weight = None
        if weight_value.dtype is not None:
            rank = layer_rank(scalars["tp_size"])
            rows_generator = torch.Generator(device=device).manual_seed(seed + 1 + rank)
            rows = torch.randn(sizes["v"], sizes["d"], generator=rows_generator) * WEIGHT_STD
            weight = rows.to(weight_value.dtype)
        return [{"input_": input_, "weight": weight} | scalars]
