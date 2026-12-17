# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs (``select_dcp_candidates``, ``model_executor/kernels/attention/dsa/dcp_indexer_rocm.py``):
torch's top-k of each row's gathered keys (``sorted=False``: a multi-block radix select over the 64-bit keys), then a
Triton launch that decodes the selected keys to token ids into the output."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3VllmDsaTopkSelectBaseline"]


class KimiK3VllmDsaTopkSelectBaseline(OpBaseline):
    def baseline(self, *, gathered, dcp_size=8, topk=2048, ids=None):
        try:
            from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import select_dcp_candidates
        except ImportError as e:
            raise NotImplementedError(
                "the DSA top-k select's baseline is vLLM's select_dcp_candidates"
            ) from e
        if ids is None:
            ids = torch.empty((gathered.shape[0], topk), dtype=torch.int32, device=gathered.device)
        select_dcp_candidates(gathered, ids)
        return {"ids": ids}
