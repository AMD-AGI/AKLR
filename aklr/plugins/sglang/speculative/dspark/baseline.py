# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline

__all__ = ["ShardArgmaxBaseline", "VerifyTailBaseline"]


class ShardArgmaxBaseline(DistOpBaseline):
    def baseline(self, *, shard, start=0, pad=0, tp_size=4, **_):
        """SGLang 1.0.0's target verify logits on TP ranks, up to the static graph's argmax: the shards all-gathered
        whole (``LogitsProcessor._logits_gatherer``: on gfx950 the TP group's ``all_gather``, RCCL's
        ``all_gather_into_tensor`` over the group and the copy of every rank's columns into its rows), the
        vocabulary's columns cast to the float32 logits buffer (``cast_to_float32_logits``) and their row argmax
        (``sampling_argmax``: ``torch.argmax`` on ROCm), here over torch.distributed's default group (validation's
        ranks). The gathered row is rank-major, its last ``pad`` columns past the vocabulary: its argmax is the
        contract's where rank k's start is k * n_cols and only the last rank pads."""
        import torch
        import torch.distributed as dist
        from sglang.kernels.ops.activation.softcap import cast_to_float32_logits

        if not dist.is_initialized() or dist.get_world_size() != tp_size:
            raise NotImplementedError(f"the TP gather needs a group of {tp_size} ranks")
        rows, cols = shard.shape
        gathered = torch.empty((tp_size * rows, cols), dtype=shard.dtype, device=shard.device)
        dist.all_gather_into_tensor(gathered, shard, group=dist.group.WORLD)
        whole = gathered.view(tp_size, rows, cols).movedim(0, 1).reshape(rows, tp_size * cols)
        logits = torch.empty((rows, tp_size * cols - pad), dtype=torch.float32, device=shard.device)
        cast_to_float32_logits(whole[:, : logits.shape[1]], logits)
        return {"index": torch.argmax(logits, dim=-1)}


class VerifyTailBaseline(OpBaseline):
    def baseline(
        self,
        *,
        candidates,
        target_predict,
        seq_lens,
        verify_lens,
        gate,
        req_pool_indices,
        history,
        relay_seq_lens,
        relay_tokens,
        simulated_correct_len=None,
        **_,
    ):
        """What SGLang 1.0.0's ``DsparkVerifyEpilogue.run_static`` launches after the target's argmax for its static
        greedy accept with the fused accept tail: static_accept_tail, the block accept lengths' copy,
        engram_commit_history and ``_scatter_future_relay``'s two scatters."""
        import torch
        from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history
        from sglang.kernels.ops.speculative.dspark.static_accept_tail import static_accept_tail

        n_reqs, width = candidates.shape
        device = candidates.device
        out = {
            name: torch.empty(n_reqs, dtype=dtype, device=device)
            for name, dtype in (
                ("correct_len", torch.int64),
                ("bonus", torch.int64),
                ("cap_trim_lens", torch.int32),
                ("commit_lens", torch.int32),
                ("new_seq_lens", torch.int64),
                ("gated_commit_lens", torch.int32),
                ("block_accept_lens", torch.int32),
            )
        }
        out["out_tokens"] = torch.empty((n_reqs, width), dtype=torch.int64, device=device)
        static_accept_tail(
            candidates=candidates,
            target_predict=target_predict.view(-1),
            seq_lens=seq_lens,
            verify_lens=verify_lens,
            gate=gate,
            correct_len_out=out["correct_len"],
            bonus_out=out["bonus"],
            cap_trim_lens_out=out["cap_trim_lens"],
            commit_lens_out=out["commit_lens"],
            new_seq_lens_out=out["new_seq_lens"],
            out_tokens_out=out["out_tokens"],
            simulated_correct_len=simulated_correct_len,
            gated_commit_lens_out=out["gated_commit_lens"],
        )
        out["block_accept_lens"].copy_(out["commit_lens"])
        engram_commit_history(
            history, candidates, req_pool_indices, out["commit_lens"], live_rows=verify_lens, gate=gate
        )
        rows = req_pool_indices.to(torch.int64)
        relay_seq_lens[rows] = out["new_seq_lens"]
        relay_tokens[rows] = out["bonus"]
        return out
