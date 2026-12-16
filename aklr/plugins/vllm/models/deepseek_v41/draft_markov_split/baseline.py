# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the draft's Markov steps on ROCm with ``--monokernel`` (``fused_markov.sample_sequential``
in ``models/deepseek_v41/amd/ops``): its logits processor's all-gather of the ranks' columns over vLLM's TP group
(``tensor_model_parallel_all_gather``), then a launch of ``_markov_step_kernel`` a step over the whole vocabulary and
``_markov_last_kernel``. vLLM's TP group is set up over the caller's process group on the first call."""

import torch

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _captures_in_vllm_graph_capture, _vllm_tp

__all__ = ["DraftMarkovSplitBaseline"]


class DraftMarkovSplitBaseline(DistOpBaseline):
    """vLLM's steps need no setup of their own: vLLM's TP group is set up at the first call."""

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (``_captures_in_vllm_graph_capture``)."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(
        self,
        *,
        logits,
        embed_weight,
        proj_weight,
        input_ids,
        anchor_idx,
        slots,
        positions,
        temperature,
        seeds,
        cache,
        tp_size=4,
        tokens=None,
    ):
        """vLLM's draft tokens; the cache rows of the steps with a slot written whole, as vLLM writes them."""
        try:
            import triton
            from vllm.models.deepseek_v41.amd.ops import fused_markov as fm
        except ImportError as e:
            raise NotImplementedError("vLLM's fused Markov steps need vLLM") from e

        n_reqs, n_steps, n_cols = logits.shape
        _vllm_tp(tp_size, logits.device)
        base = logits.view(n_reqs * n_steps, n_cols)
        if tp_size > 1:
            from vllm.distributed.parallel_state import get_tp_group

            base = get_tp_group().all_gather(base, -1)
        vocab = base.shape[-1]
        base = base.view(n_reqs, n_steps, vocab)
        tokens = (
            torch.empty((n_reqs, n_steps), dtype=torch.int64, device=logits.device)
            if tokens is None
            else tokens
        )
        bufs = fm._scratch(logits.device, vocab, False)
        nb = triton.cdiv(vocab, fm.BLOCK)
        nb2 = triton.next_power_of_2(nb)
        for step in range(n_steps):
            prev_max, prev_arg = bufs[(step + 1) % 2]
            out_max, out_arg = bufs[step % 2]
            fm._markov_step_kernel[(nb,)](
                prev_max, prev_arg, input_ids, anchor_idx, tokens, tokens.stride(0), embed_weight, proj_weight,
                base[:, step], base.stride(0), cache, cache.stride(0), cache.stride(1), slots, slots.stride(0),
                positions, positions.stride(0), temperature, seeds, out_max, out_arg, vocab, nb, STEP=step,
                ROWS=n_reqs, RANK=embed_weight.shape[1], BLOCK=fm.BLOCK, K_CHUNK=fm.K_CHUNK, BLOCKS_POW2=nb2,
                USE_FP64=False, num_warps=fm.NUM_WARPS,
            )  # fmt: skip
        last_max, last_arg = bufs[(n_steps - 1) % 2]
        fm._markov_last_kernel[(n_reqs,)](
            last_max, last_arg, tokens, tokens.stride(0), nb, STEP=n_steps - 1, BLOCKS_POW2=nb2
        )  # fmt: skip
        return {"tokens": tokens, "cache": cache}
