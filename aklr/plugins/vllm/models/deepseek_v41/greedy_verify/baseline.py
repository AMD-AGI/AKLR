# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the same step, with its own functions, from each rank's logits columns on: the TP
group's all-gather along the columns (vLLM's base communicator's, ``all_gather_into_tensor`` over the default group,
then the columns side by side), the columns past the vocabulary cut, ``RejectionSampler.__call__``'s kernels for a
step of greedy requests (``gather_draft_sampled``, the chunk's offsets, ``rejection_sample``,
``get_num_sampled_and_rejected``), ``GPUModelRunner._get_num_drafted_and_verified``'s torch ops and
``post_update``.

What vLLM's input batch carries beside the call's tensors (each row's request slot and its place in the request) is
made once a call's tensors, at the call the bench makes before it times; so are the requests' temperatures, all 0.
vLLM verifies greedy requests without its draft logits cache (the stats kernel's greedy branch reads only the
target's logits), so none is passed."""

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["GreedyVerifyBaseline"]


class GreedyVerifyBaseline(DistOpBaseline):
    def setup(self):
        self._batch = None

    def _expanded(self, idx_mapping, cu_num_logits, n_slots):
        """vLLM's InputBatch.expanded_idx_mapping and expanded_local_pos, and the slots' temperatures."""
        key = (idx_mapping.data_ptr(), cu_num_logits.data_ptr(), idx_mapping.shape[0], n_slots)
        if self._batch is None or self._batch[0] != key:
            rows = cu_num_logits.diff().cpu()
            slots = idx_mapping.cpu().repeat_interleave(rows)
            local = torch.cat([torch.arange(int(n), dtype=torch.int32) for n in rows])
            device = idx_mapping.device
            temperature = torch.zeros(n_slots, dtype=torch.float32, device=device)
            self._batch = (key, slots.to(device), local.to(device), temperature)
        return self._batch[1:]

    def baseline(
        self,
        *,
        logits,
        idx_mapping,
        cu_num_logits,
        logits_indices,
        input_ids,
        positions,
        seq_lens,
        query_start_loc,
        prefill_len,
        seeds,
        draft_tokens,
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        all_token_ids,
        total_len,
        tp_size=4,
        rates=None,
        sampled=None,
        num_sampled=None,
        num_rejected=None,
        num_drafted=None,
        num_verified=None,
    ):
        """vLLM's outputs of the step; the request state written in place."""
        try:
            from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected, post_update
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
        except ImportError as e:
            raise NotImplementedError("vLLM's rejection sampler needs vLLM") from e

        n_logits, n_cols = logits.shape
        expanded_idx_mapping, expanded_local_pos, temperature = self._expanded(
            idx_mapping, cu_num_logits, draft_tokens.shape[0]
        )
        # LogitsProcessor._gather_logits: the base communicator's all-gather along the last dim, then the vocabulary
        gathered = torch.empty((tp_size * n_logits, n_cols), dtype=logits.dtype, device=logits.device)
        dist.all_gather_into_tensor(gathered, logits)
        gathered = (
            gathered.reshape(tp_size, n_logits, n_cols).movedim(0, 1).reshape(n_logits, tp_size * n_cols)
        )
        target = gathered[:, : output_bin_counts.shape[1]]
        # RejectionSampler.__call__ on one chunk
        draft_sampled, pos = gather_draft_sampled(
            input_ids, positions, logits_indices, expanded_idx_mapping, expanded_local_pos, prefill_len
        )
        chunk_cu_num_logits = cu_num_logits[: idx_mapping.shape[0] + 1] - 0
        sampled, num_sampled = rejection_sample(
            target,
            None,
            draft_sampled,
            chunk_cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            seeds,
            draft_tokens.shape[1],
            rates,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
        )
        # GPUModelRunner._get_num_drafted_and_verified
        num_drafted = (draft_tokens[idx_mapping] != -1).sum(dim=-1)
        num_verified = torch.minimum(cu_num_logits.diff() - 1, num_drafted)
        # GPUModelRunner.postprocess_sampled
        post_update(
            idx_mapping,
            num_computed_tokens,
            last_sampled_tokens,
            output_bin_counts,
            sampled,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
        )
        return {
            "sampled": sampled,
            "num_sampled": num_sampled,
            "num_rejected": num_rejected,
            "num_drafted": num_drafted,
            "num_verified": num_verified,
        }
