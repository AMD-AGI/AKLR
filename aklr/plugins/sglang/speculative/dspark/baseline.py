# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline

__all__ = [
    "RelayGatherBaseline",
    "ReplayInputsBaseline",
    "ShardArgmaxBaseline",
    "SimulatedStepBaseline",
    "StepInputsBaseline",
    "StepResultsBaseline",
    "VerifyTailBaseline",
]


class ShardArgmaxBaseline(DistOpBaseline):
    def baseline(self, *, shard, pad=0, tp_size=4, **_):
        """SGLang 1.0.0's target verify logits on TP ranks, up to the static graph's argmax: the shards all-gathered
        whole (``LogitsProcessor._logits_gatherer``: on gfx950 the TP group's ``all_gather``, RCCL's
        ``all_gather_into_tensor`` over the group and the copy of every rank's columns into its rows), the
        vocabulary's columns (all but the gathered row's last ``pad``) cast to the float32 logits buffer
        (``cast_to_float32_logits``) and their row argmax (``sampling_argmax``: ``torch.argmax`` on ROCm), here over
        torch.distributed's default group (validation's ranks)."""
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


class StepResultsBaseline(OpBaseline):
    def baseline(self, *, next_token_ids, accept_lens, block_accept_lens, **call):
        """SGLang 1.0.0's ``GenerationBatchResult.copy_to_cpu`` for these three: ``async_d2h``'s copy of each, one
        at a time, into the call's outputs. Timed on device outputs: the timer cannot read a copy to the host."""
        import torch

        out = {}
        for name, tensor in (
            ("next_token_ids_out", next_token_ids),
            ("accept_lens_out", accept_lens),
            ("block_accept_lens_out", block_accept_lens),
        ):
            target = call.get(name)
            out[name] = torch.empty_like(tensor) if target is None else target
            out[name].copy_(tensor, non_blocking=True)
        return out


class ReplayInputsBaseline(OpBaseline):
    def baseline(
        self,
        *,
        input_ids,
        positions,
        out_cache_loc,
        req_pool_indices,
        seq_lens,
        metadata_out_cache_loc,
        **call,
    ):
        """What SGLang 1.0.0 launches for these on DeepSeek-V4's HIP radix backend: ``load_batch``'s copy of the
        batch into the graph's buffers (the registry's ``_grouped_foreach_copy_``), then the out-of-graph metadata's
        cache slots: ``F.pad`` of the graph's out_cache_loc to its tokens, copied into the captured metadata."""
        import torch
        import torch.nn.functional as F
        from sglang.srt.model_executor.cuda_graph_buffer_registry import _grouped_foreach_copy_

        srcs = {
            "graph_input_ids": input_ids,
            "graph_positions": positions,
            "graph_out_cache_loc": out_cache_loc,
            "graph_req_pool_indices": req_pool_indices,
            "graph_seq_lens": seq_lens,
        }
        out = {
            name: torch.empty_like(src) if call.get(name) is None else call[name]
            for name, src in srcs.items()
        }
        _grouped_foreach_copy_(list(out.values()), list(srcs.values()))
        padding = metadata_out_cache_loc.shape[0] - out_cache_loc.shape[0]
        metadata_out_cache_loc.copy_(F.pad(out["graph_out_cache_loc"], (0, padding), value=0))
        return out | {"metadata_out_cache_loc": metadata_out_cache_loc}


class SimulatedStepBaseline(OpBaseline):
    def baseline(self, *, correct_len, simulated_correct_len=3, simulated_bonus_seed=1, seed=None, **_):
        """SGLang 1.0.0's ``TargetVerifyExecutor.begin_simulated_step`` after its draws: two fills."""
        import torch

        if seed is None:
            seed = torch.empty((1,), dtype=torch.int32, device=correct_len.device)
        correct_len.fill_(simulated_correct_len)
        seed.fill_(simulated_bonus_seed)
        return {"seed": seed}


class RelayGatherBaseline(OpBaseline):
    def baseline(self, *, future_indices, new_seq_lens, output_tokens, **_):
        """SGLang 1.0.0's ``FutureMap`` for a DSpark decode: ``resolve_seq_lens_cpu``'s gather of the lengths, then
        ``_resolve_spec_extras``' of the bonus tokens."""
        return {"seq_lens": new_seq_lens[future_indices], "bonus_tokens": output_tokens[future_indices]}


class StepInputsBaseline(OpBaseline):
    def baseline(
        self,
        *,
        next_token_ids,
        accept_lens,
        block_accept_lens,
        future_indices,
        new_seq_lens,
        output_tokens,
        req_pool_indices,
        req_to_token,
        draft_ids,
        ticket=1,
        simulated_correct_len=3,
        simulated_bonus_seed=1,
        **_,
    ):
        """What SGLang 1.0.0 launches for these: ``copy_to_cpu``'s copies and its event, ``FutureMap``'s two gathers,
        ``alloc_verify_window``'s ``assign_extend_cache_locs_uniform_func``, ``load_batch``'s and the metadata's
        copies for the draft graph, ``begin_simulated_step``'s fills, and the same copies for the target verify's.
        The ticket is a fill where SGLang records an event."""
        import torch
        from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_uniform_func

        n_draft_tokens = draft_ids.shape[0]
        width = n_draft_tokens + 1
        copied = {
            "next_token_ids_out": next_token_ids,
            "accept_lens_out": accept_lens,
            "block_accept_lens_out": block_accept_lens,
        }
        out = {name: torch.empty_like(t).copy_(t, non_blocking=True) for name, t in copied.items()}
        out["results_done"] = torch.empty((1,), dtype=torch.int64, device=draft_ids.device).fill_(ticket)
        out |= RelayGatherBaseline().baseline(
            future_indices=future_indices, new_seq_lens=new_seq_lens, output_tokens=output_tokens
        )
        positions = torch.empty((1, width), dtype=torch.int64, device=draft_ids.device)
        cache_loc = assign_extend_cache_locs_uniform_func(
            req_pool_indices,
            req_to_token,
            out["seq_lens"],
            1,
            width,
            draft_ids.device,
            positions_out=positions,
            anchor_src=out["bonus_tokens"],
            anchor_out=draft_ids.view(1, n_draft_tokens),
        )
        positions = positions.view(-1)
        out |= {"positions": positions, "cache_loc": cache_loc, "draft_ids": draft_ids}

        def replay(graph, n, input_ids, reqs):
            loaded = ReplayInputsBaseline().baseline(
                input_ids=input_ids,
                positions=positions[:n],
                out_cache_loc=cache_loc[:n],
                req_pool_indices=req_pool_indices,
                seq_lens=out["seq_lens"],
                metadata_out_cache_loc=torch.empty((n,), dtype=torch.int32, device=draft_ids.device),
            )
            out[f"{graph}_positions"] = loaded["graph_positions"]
            out[f"{graph}_cache_loc"] = loaded["graph_out_cache_loc"]
            out[f"{graph}_metadata_cache_loc"] = loaded["metadata_out_cache_loc"]
            out.update({name: loaded[name] for name in reqs})
            return loaded["graph_input_ids"]

        reqs = ("graph_req_pool_indices", "graph_seq_lens")
        out["draft_input_ids"] = replay("draft", n_draft_tokens, draft_ids, reqs)
        out["correct_len"] = torch.empty((1,), dtype=torch.int64, device=draft_ids.device)
        out |= SimulatedStepBaseline().baseline(
            correct_len=out["correct_len"],
            simulated_correct_len=simulated_correct_len,
            simulated_bonus_seed=simulated_bonus_seed,
        )
        replay("verify", width, cache_loc, ())
        return out
