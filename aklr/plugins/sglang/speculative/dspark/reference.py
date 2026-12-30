# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import DistOpReference, OpReference

__all__ = [
    "RelayGatherReference",
    "ReplayInputsReference",
    "ShardArgmaxReference",
    "SimulatedStepReference",
    "StepResultsReference",
    "VerifyTailReference",
]

_NO_INDEX = 2**31 - 1


def _best(values, indices):
    """The best ``(value, index)`` along the last dim in torch.argmax's order: a NaN first, then the greater value,
    then the lower index."""
    is_nan = values.isnan()
    has_nan = is_nan.any(-1, keepdim=True)
    top = values.masked_fill(is_nan, -torch.inf).amax(-1, keepdim=True)
    is_best = torch.where(has_nan, is_nan, values == top)
    at = indices.masked_fill(~is_best, torch.iinfo(torch.int64).max).argmin(-1, keepdim=True)
    return values.gather(-1, at).squeeze(-1), indices.gather(-1, at).squeeze(-1)


class ShardArgmaxReference(DistOpReference):
    def reference(self, calls, rank):
        """The best of the gathered row's columns before its padding, rank k's from k * n_cols on, after a column that
        no rank's beats, ``(-inf, 2**31 - 1)``."""
        shard = calls[rank]["shard"]
        (rows, cols), device = shard.shape, shard.device
        values = [torch.full((rows, 1), -torch.inf, device=device)]
        indices = [torch.full((1,), _NO_INDEX, dtype=torch.int64, device=device)]
        for k, call in enumerate(calls):
            pad = call.get("pad", 0) if k == len(calls) - 1 else 0
            valid = max(0, cols - pad)
            values.append(call["shard"][:, :valid].to(device).float())
            indices.append(torch.arange(k * cols, k * cols + valid, device=device))
        index = torch.cat(indices).expand(rows, -1)
        return {"index": _best(torch.cat(values, -1), index)[1]}


class VerifyTailReference(OpReference):
    def reference(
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
        """The accept per request, then the history and relay rows of its slot written as one copy each."""
        n_reqs, width = candidates.shape
        drafts = candidates[:, 1:]
        if simulated_correct_len is None:
            matches = (drafts == target_predict[:, :-1]).long()
            correct = matches.cumprod(-1).sum(-1)
        else:
            correct = simulated_correct_len.expand(n_reqs)
        bonus = target_predict.gather(1, correct[:, None]).squeeze(1)
        commit = correct + 1
        new_seq_lens = seq_lens + commit
        cols = torch.arange(width, device=candidates.device)
        kept = torch.nn.functional.pad(drafts, (0, 1)).masked_fill(cols >= correct[:, None], 0)
        out_tokens = torch.where(cols == correct[:, None], bonus[:, None], kept)
        slots = req_pool_indices
        history_width = history.shape[1]
        history = history.clone()
        live = (verify_lens != 0) & (gate[0] != 0)
        window = torch.cat([history[slots], candidates.to(history.dtype)], 1)
        last = window.gather(1, commit[:, None] + torch.arange(history_width, device=candidates.device))
        history[slots[live]] = last[live]
        relay_seq_lens, relay_tokens = relay_seq_lens.clone(), relay_tokens.clone()
        relay_seq_lens[slots] = new_seq_lens
        relay_tokens[slots] = bonus
        commit_lens = commit.int()
        return {
            "correct_len": correct,
            "bonus": bonus,
            "cap_trim_lens": torch.zeros_like(commit_lens),
            "commit_lens": commit_lens,
            "new_seq_lens": new_seq_lens,
            "out_tokens": out_tokens,
            "gated_commit_lens": torch.minimum(commit_lens, verify_lens.int()) * gate[0],
            "block_accept_lens": commit_lens,
            "history": history,
            "relay_seq_lens": relay_seq_lens,
            "relay_tokens": relay_tokens,
        }


class StepResultsReference(OpReference):
    def reference(self, *, next_token_ids, accept_lens, block_accept_lens, **_):
        """Each tensor's copy."""
        return {
            "next_token_ids_out": next_token_ids.clone(),
            "accept_lens_out": accept_lens.clone(),
            "block_accept_lens_out": block_accept_lens.clone(),
        }


class ReplayInputsReference(OpReference):
    def reference(
        self, *, input_ids, positions, out_cache_loc, req_pool_indices, seq_lens, metadata_out_cache_loc, **_
    ):
        """Each input's copy; the cache slots as int32, zero-padded to the graph's tokens."""
        padding = metadata_out_cache_loc.shape[0] - out_cache_loc.shape[0]
        return {
            "graph_input_ids": input_ids.clone(),
            "graph_positions": positions.clone(),
            "graph_out_cache_loc": out_cache_loc.clone(),
            "graph_req_pool_indices": req_pool_indices.clone(),
            "graph_seq_lens": seq_lens.clone(),
            "metadata_out_cache_loc": torch.nn.functional.pad(out_cache_loc, (0, padding)).to(torch.int32),
        }


class SimulatedStepReference(OpReference):
    def reference(self, *, correct_len, simulated_correct_len=3, simulated_bonus_seed=1, **_):
        """The drawn length and seed, one element each."""
        return {
            "correct_len": torch.full_like(correct_len, simulated_correct_len),
            "seed": torch.full((1,), simulated_bonus_seed, dtype=torch.int32, device=correct_len.device),
        }


class RelayGatherReference(OpReference):
    def reference(self, *, future_indices, new_seq_lens, output_tokens, **_):
        """The relay's rows of the requests' slots."""
        return {"seq_lens": new_seq_lens[future_indices], "bonus_tokens": output_tokens[future_indices]}
