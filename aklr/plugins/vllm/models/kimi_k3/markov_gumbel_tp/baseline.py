# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1 image runs (``akr_sampling.markov_sequential``): amd_kernels' whole-vocabulary chain
(``sampling.markov_gumbel_common.markov_gumbel_fused``), every rank over all of ``w2``, with the one zeroed scratch it
keeps a device (``akr_sampling.setup_speculator``); else, where amd_kernels does not serve the call, vLLM's loop as
``_sample_sequential`` runs it: the Markov embedding, the bias GEMV, the bf16 add and vLLM's Gumbel sampler a step."""

import torch

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["KimiK3MarkovGumbelTpBaseline"]


class KimiK3MarkovGumbelTpBaseline(DistOpBaseline):
    def __init__(self) -> None:
        # amd_kernels' scratch by device, made once (zeroed; the kernel owns it from then on)
        self._scratch: dict[torch.device, torch.Tensor] = {}

    def teardown(self) -> None:
        self._scratch = {}

    def baseline(self, *, base, w1, w2, input_ids, anchor_idx, idx_mapping, sample_pos, temperature, seeds,
                 row_mapping, cache, tp_size=8, tokens=None):  # fmt: skip
        n, k, _ = base.shape
        tokens = torch.empty(n, k, dtype=torch.int64, device=base.device) if tokens is None else tokens
        args = (
            base,
            w1,
            w2,
            input_ids,
            anchor_idx,
            tokens,
            idx_mapping,
            sample_pos,
            temperature,
            seeds,
            cache,
        )
        if not self._amd_kernels(*args, row_mapping):
            self._loop(*args, row_mapping)
        return {"tokens": tokens}

    def _amd_kernels(self, base, w1, w2, input_ids, anchor_idx, tokens, idx_mapping, sample_pos, temperature, seeds,
                     cache, row_mapping) -> bool:  # fmt: skip
        """amd_kernels' launch where it serves the call (False where it is not there or declines)."""
        try:
            from amd_kernels.sampling import markov_gumbel_common as mg
        except ImportError:
            return False
        if not mg.available() or tuple(w1.shape) not in mg.markov_gumbel_fused_shapes():
            return False
        device = base.device
        if device not in self._scratch:
            words = mg.markov_scratch_dwords(w1, mg.markov_max_rows(w1))
            self._scratch[device] = torch.zeros(words, dtype=torch.int32, device=device)
        args = (base, w1, w2, input_ids.to(torch.int32), anchor_idx, tokens, idx_mapping, sample_pos, temperature,
                seeds, cache, self._scratch[device], row_mapping)  # fmt: skip
        if mg.markov_gumbel_fused_unsupported_reason(*args) is not None:
            return False
        mg.markov_gumbel_fused(*args)
        return True

    @staticmethod
    def _loop(base, w1, w2, input_ids, anchor_idx, tokens, idx_mapping, sample_pos, temperature, seeds, cache,
              row_mapping) -> None:  # fmt: skip
        """vLLM's loop: a step's bias GEMV (torch's F.linear on the replicated w2), the bf16 add, gumbel_sample."""
        try:
            from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        except ImportError as e:
            raise NotImplementedError("the Markov chain's baseline needs amd_kernels or vLLM") from e
        prev = input_ids[anchor_idx].long()
        for s in range(base.shape[1]):
            logits = base[:, s] + torch.nn.functional.linear(w1[prev], w2)
            col = torch.tensor(s, dtype=torch.int64, device=base.device)
            prev = gumbel_sample(logits, idx_mapping[:, s], temperature, seeds, sample_pos[:, s] - 1, True, True,
                                 logits_cache=cache, logits_cache_col=col, logits_cache_row_mapping=row_mapping)  # fmt: skip
            tokens[:, s] = prev
