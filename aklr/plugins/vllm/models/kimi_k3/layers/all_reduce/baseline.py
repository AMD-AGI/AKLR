# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline, aiter_on


class KimiK3AllReduceBaseline(KimiK3TpBaseline):
    """vLLM's all-reduce of its TP group: AITER's up to the size AITER takes, RCCL's past it."""

    def run(self, partial: torch.Tensor) -> torch.Tensor:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.distributed import tensor_model_parallel_all_reduce

            return tensor_model_parallel_all_reduce(partial)  # type: ignore[no-any-return]  # vLLM's

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB of a rank's rows summed a second."""
        return {"GB/s": inputs["partial"].nbytes / ms / 1e6}
