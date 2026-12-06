# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.24.dev809 runs on gfx950 for a DFLASH MLA draft's block under decode context parallelism
(forward_absorb_rocm_prepare's rotary_emb, forward_absorb_rocm_core's two torch.cat, and the FP8 KV pool's
casts of the key it is handed): aiter's cached RoPE of both channels in one launch, a concatenation each for q
and for the key window, and a cast each for the key's two parts."""

import types

import torch
from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.models.dflash.reference import NOPE_DIM, ROPE_DIM

__all__ = [
    "DflashArgmaxPickBaseline",
    "DflashCommitStepsBaseline",
    "DflashConvKernelProjectionBaseline",
    "DflashShardArgmaxBaseline",
    "DflashShardTopkBaseline",
    "DflashTopkPickBaseline",
    "MlaKvStoreFp8CastBaseline",
    "MlaQkAbsorbRopeCatBaseline",
    "MlaQkRopeCatBaseline",
]


class MlaQkRopeCatBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        positions,
        cos_cache,
        sin_cache,
        storage="row_major",
        q=None,
        k=None,
        k_nope_fp8=None,
        k_rope_fp8=None,
    ):
        """aiter's rope_cached_positions_2c kernel as aiter.rotary_embedding's forward_hip calls it (GPT-J
        pairs, the tables' front half reused), into buffers of its own where sglang rotates in place, then
        torch.cat as forward_absorb_rocm_core calls it."""
        import aiter

        rows = positions.shape[0]
        q_turned = q_rope.new_empty((1, rows, q_rope.shape[0] // rows, ROPE_DIM))
        k_turned = k_rope.new_empty((1, rows, 1, ROPE_DIM))
        aiter.rope_cached_positions_2c_fwd_impl(
            q_turned,
            k_turned,
            q_rope.view(1, rows, -1, ROPE_DIM),
            k_rope.view(1, rows, 1, ROPE_DIM),
            cos_cache.view(-1, 1, 1, ROPE_DIM // 2),
            sin_cache.view(-1, 1, 1, ROPE_DIM // 2),
            positions.view(1, rows),
            1,
            True,
            False,
        )
        q = torch.cat((q_nope.view(rows, -1, NOPE_DIM), q_turned[0]), dim=-1, out=q)
        k = torch.cat((k_nope, k_turned[0]), dim=-1, out=k)
        # MLATokenToKVPool._write_mla_kv_buffer's casts of a bf16 key for an FP8 pool, before its scatter
        return {
            "q": q,
            "k": k,
            "k_nope_fp8": k_nope.to(torch.float8_e4m3fn),
            "k_rope_fp8": k_turned[0].to(torch.float8_e4m3fn),
        }


# w_kc's rows as sglang holds a DCP replica of them: (heads, 128, 512) contiguous, made once per weight
_KEY_REPLICAS = WeakTensorKeyDictionary()


class MlaQkAbsorbRopeCatBaseline(MlaQkRopeCatBaseline):
    def baseline(
        self,
        *,
        q_nope,
        w_kc,
        q_rope,
        k_nope,
        k_rope,
        positions,
        cos_cache,
        sin_cache,
        storage="row_major",
        q=None,
        k=None,
        k_nope_fp8=None,
        k_rope_fp8=None,
    ):
        """forward_absorb_rocm_prepare's torch.bmm of the replicated queries' (heads, tokens, 128) view and
        the replica w_kc_qrep, a contiguous (heads, 128, 512) tensor, into the transposed view of a (tokens,
        heads, 512) buffer, then MlaQkRopeCatBaseline's launches on that buffer. The contract's w_kc is the
        replica's rows, 512 first: the replica is made from them once per weight, outside the timed calls
        after the first."""
        replica = _KEY_REPLICAS.get(w_kc)
        if replica is None:
            replica = _KEY_REPLICAS[w_kc] = w_kc.transpose(1, 2).contiguous()
        heads = w_kc.shape[0]
        rows = q_nope.shape[0] // heads
        queries = q_nope.as_strided(
            (rows, heads, q_nope.shape[-1]), (heads * q_nope.stride(0), q_nope.stride(0), 1)
        )
        absorbed = q_nope.new_empty((rows, heads, NOPE_DIM))
        torch.bmm(queries.transpose(0, 1), replica, out=absorbed.transpose(0, 1))
        return super().baseline(
            q_nope=absorbed.view(rows * heads, 1, NOPE_DIM),
            q_rope=q_rope,
            k_nope=k_nope,
            k_rope=k_rope,
            positions=positions,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            storage=storage,
            q=q,
            k=k,
            k_nope_fp8=k_nope_fp8,
            k_rope_fp8=k_rope_fp8,
        )


class MlaKvStoreFp8CastBaseline(OpBaseline):
    def baseline(
        self, *, k_nope, k_rope, loc, kv_buffer, cp_world_size=8, storage="row_major", rank=0, no_values=None
    ):
        """What sglang 0.5.24's MLATokenToKVPool._write_mla_kv_buffer runs for a bf16 key and a plain FP8 pool
        under DCP: a cast each of k_nope and k_rope, then the DCP-sharded scatter that skips slot 0
        (set_mla_kv_buffer_dcp_sharded_triton's kernel, the rank given here instead of read from sglang)."""
        from sglang.kernels.ops.kvcache.mla_buffer import _set_mla_kv_buffer_impl

        _set_mla_kv_buffer_impl(
            kv_buffer,
            loc,
            k_nope.to(torch.float8_e4m3fn).view(torch.uint8),
            k_rope.to(torch.float8_e4m3fn).view(torch.uint8),
            reserved_skip_index=0,
            dcp_world_size=cp_world_size,
            dcp_rank=rank,
        )
        return {
            "no_values": torch.empty(0, dtype=torch.float32, device=kv_buffer.device)
            if no_values is None
            else no_values
        }


class DflashCommitStepsBaseline(OpBaseline):
    def baseline(
        self, *, seq_lens_pre, seq_lens_post, commit_lens, track_interval, last_steps=None, track_steps=None
    ):
        """DFlashWorkerV2._update_target_mamba_state_after_verify's torch calls where its fused kernel is
        off (sglang 0.5.24 keeps it for CUDA) and the batch tracks states: a launch each."""
        last_correct_step_indices = commit_lens.to(torch.int64) - 1
        to_track_mask = seq_lens_pre // track_interval != seq_lens_post // track_interval
        tracking_point = seq_lens_post // track_interval * track_interval
        to_track_ith = torch.clamp(tracking_point - seq_lens_pre - 1, min=0)
        can_track_mask = to_track_mask & (to_track_ith < commit_lens.to(to_track_ith.dtype))
        mamba_steps_to_track = torch.where(
            can_track_mask,
            to_track_ith.to(torch.int64),
            torch.full_like(to_track_ith, -1, dtype=torch.int64),
        )
        return {"last_steps": last_correct_step_indices, "track_steps": mamba_steps_to_track}


class DflashConvKernelProjectionBaseline(OpBaseline):
    def baseline(self, *, hidden_states, weight, coefficients=None):
        """UnquantizedLinearMethod.apply, as the ReplicatedLinear kernel_projection's forward calls it without
        a bias (sglang's table of tuned Kimi-K3.1 GEMMs has no entry of this shape: hipBLASLt's)."""
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return {
            "coefficients": UnquantizedLinearMethod().apply(
                types.SimpleNamespace(weight=weight), hidden_states
            )
        }


class DflashShardArgmaxBaseline(OpBaseline):
    def baseline(self, *, logits, score_table, valid_width, col_offset, out=None):
        """The served path's steps on the rank's own columns, in torch calls: each logit's score (sglang's cast
        and softcap of the gathered row; here the table's entry at its bits), torch's max of each row, the row
        of out. sglang's own kernel of a shard, softcap_row_argmax, computes the cap from its value and takes
        no table."""
        rows, width = logits.shape
        valid = max(0, min(int(valid_width), width))
        out = torch.zeros(rows, 4, dtype=torch.float32, device=logits.device)
        if not valid:
            out[:, 0], out[:, 1] = -torch.inf, float(col_offset)
            return {"out": out}
        bits = logits.contiguous().view(torch.int16)[:, :valid].to(torch.int32) & 0xFFFF
        score, col = score_table[bits].max(dim=1)
        out[:, 0], out[:, 1] = score, (col + col_offset).to(torch.float32)
        return {"out": out}


class DflashArgmaxPickBaseline(OpBaseline):
    def baseline(self, *, gathered, token_ids=None):
        """LogitsProcessor.deferred_argmax's lines after its all-gather (sglang 0.5.24): torch.argmax of the
        ranks' scores, a gather of that rank's token, the cast to int64."""
        best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
        return {"token_ids": gathered[..., 1].gather(0, best_rank).squeeze(0).long()}


class DflashShardTopkBaseline(OpBaseline):
    def baseline(self, *, logits, col_offset, out):
        """sglang 0.5.24's candidate_topk on a rank's shard up to its gathers, flashinfer's top_k absent (the ROCm
        image): torch.topk of the logits, the ids moved to the vocabulary, the values made float32. They stay
        the two tensors sglang's two all-gathers take: nothing packs them into out."""
        values, ids = torch.topk(logits, out.shape[1], dim=-1)
        return {"values": values.float(), "global_ids": ids.long() + int(col_offset)}


class DflashTopkPickBaseline(OpBaseline):
    def baseline(self, *, gathered, token_ids=None, values=None):
        """sglang 0.5.24's candidate_topk after its gathers: each gather's copy of the ranks' rows into one row
        (all_gather along the last dim; the ids int64, as NCCL gathers them), torch.topk of the values, the
        gather of their ids."""
        ranks, rows, k, _pair = gathered.shape
        row_values = gathered[..., 0].permute(1, 0, 2).reshape(rows, ranks * k)
        row_ids = torch.empty((rows, ranks * k), dtype=torch.int64, device=gathered.device)
        row_ids.view(rows, ranks, k).copy_(gathered[..., 1].permute(1, 0, 2))
        top_values, picked = torch.topk(row_values, k, dim=-1)
        return {"token_ids": torch.gather(row_ids, -1, picked).long(), "values": top_values}
