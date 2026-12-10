# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
import sys
import weakref

import torch
from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.dflash.contract import (
    DFLASH_ARGMAX_PICK,
    DFLASH_COMMIT_STEPS,
    DFLASH_CONV_KERNEL_PROJECTION,
    DFLASH_SHARD_ARGMAX,
    DFLASH_SHARD_TOPK,
    DFLASH_TOPK_PICK,
    MAX_COLUMNS,
    MLA_KV_STORE_FP8_CAST,
    MLA_QK_ABSORB_ROPE_CAT,
    MLA_QK_ROPE_CAT,
    QUERY_DIM,
)
from aklr.plugins.sglang.models.dflash.reference import NOPE_DIM, ROPE_DIM, SCORE_TABLE_SIZE

__all__ = [
    "DflashAttention",
    "DflashGroupedConv",
    "DflashWorker",
    "MlaRocmModule",
    "SglangDflash",
    "dflash_argmax_pick",
    "dflash_attention",
    "dflash_commit_steps",
    "dflash_conv_kernel_projection",
    "dflash_shard_argmax",
    "dflash_shard_topk",
    "dflash_topk_pick",
    "dflash_worker",
    "grouped_conv",
    "mla_kv_store_fp8_cast",
    "mla_qk_absorb_rope_cat",
    "mla_qk_rope_cat",
    "mla_rocm_module",
    "sglang_dflash",
]

_DFLASH = "sglang.srt.models.dflash"
_ATTN = "sglang.srt.models.dflash.DFlashMLAAttention"
_MODULE = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"
_VERSIONS = ("0.5.24.dev809",)


class DflashAttention:
    """sglang 0.5.24's DFlashMLAAttention as the DFLASH routes read it: what the layer keeps or runs under
    sglang's private names, each read when the route reads it (``dflash_attention``)."""

    def __init__(self, attn):
        self.attn = attn

    @property
    def mono_pre(self):
        """The monokernel front the layer was given, or None (sgl-amd-mono sets it on the instance)."""
        return self.attn.__dict__.get("_mono_pre")

    def dcp_project_before_merge(self):
        """Whether the layer's DCP reduce projects the partials before it merges them."""
        return self.attn._dcp_project_before_merge()

    def dcp_project_partials(self, attn_output):
        """The layer's projection of the ranks' attention partials before the reduce."""
        return self.attn._dcp_project_partials(attn_output)

    def split_q_nope_pe(self, q, latent_cache):
        """The layer's split of the queries and the latent cache: (q_nope, q_pe, k_pe)."""
        return self.attn._split_q_nope_pe(q, latent_cache)

    def applies_rope_in_prepare(self, forward_batch):
        """Whether the layer's prepare rotates q_pe and k_pe (with AKLR on, through the route on it)."""
        return self.attn._applies_rope_in_prepare(forward_batch)


def dflash_attention(attn) -> DflashAttention:
    """``attn`` (sglang 0.5.24's DFlashMLAAttention) as the DFLASH routes read it."""
    return DflashAttention(attn)


class MlaRocmModule:
    """sglang 0.5.24's forward_mla_rocm module's private names the DFLASH routes read, each when the route reads
    it (``mla_rocm_module``)."""

    def __init__(self, module):
        self.module = module

    @property
    def use_aiter(self):
        """Whether sglang's MLA forward takes aiter's path."""
        return self.module._use_aiter

    @property
    def use_aiter_gfx95(self):
        """Whether it takes aiter's gfx95 path."""
        return self.module._use_aiter_gfx95

    def is_block_scale_fp8(self, linear):
        """Whether ``linear`` holds block-scaled FP8 weights."""
        return self.module._is_block_scale_fp8(linear)


def mla_rocm_module(module) -> MlaRocmModule:
    """``module`` (sglang 0.5.24's forward_mla_rocm) as the DFLASH routes read it."""
    return MlaRocmModule(module)


@api(MLA_QK_ROPE_CAT)
def mla_qk_rope_cat(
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
): ...


@api(MLA_QK_ABSORB_ROPE_CAT)
def mla_qk_absorb_rope_cat(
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
): ...


@api(MLA_KV_STORE_FP8_CAST)
def mla_kv_store_fp8_cast(
    k_nope, k_rope, loc, kv_buffer, cp_world_size=8, storage="row_major", rank=0, no_values=None
): ...


@sglang_route("sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer", versions=_VERSIONS)
def _write_mla_kv_buffer(self, dst_buffer, loc, cache_k_nope, cache_k_rope):
    """_write_mla_kv_buffer's last branch for a plain FP8 pool handed a bf16 key (a DFLASH MLA draft's pool at
    each append of the target's context): its two casts and the scatter at this rank's rows as one op call.
    A pool that quantizes, casts inside its scatter or is not FP8, a key already in the pool's dtype, and any
    other shapes stay with sglang."""
    from sglang.srt.runtime_context import get_parallel

    if not (
        _casts_to_fp8(self)
        and isinstance(cache_k_rope, torch.Tensor)
        and isinstance(cache_k_nope, torch.Tensor)
        and loc.dim() == 1
        and loc.dtype == torch.int64
        and loc.is_contiguous()
        and dst_buffer.element_size() == 1
        and dst_buffer.is_contiguous()
        and dst_buffer.shape[-1] == NOPE_DIM + ROPE_DIM
    ):
        return FallbackReason.OUT_OF_CONTRACT
    tokens = loc.shape[0]
    k_nope, k_rope = _rows(cache_k_nope, NOPE_DIM, tokens), _rows(cache_k_rope, ROPE_DIM, tokens)
    if k_nope is None or k_rope is None:
        return FallbackReason.OUT_OF_CONTRACT
    # as _scatter_mla_rows picks its kernel's owner rule
    if self.write_loc_is_dcp_resolved or self.dcp_replicated:
        world, rank = 1, 0
    else:
        world, rank = get_parallel().attn_dcp_size, get_parallel().attn_dcp_rank
    out = mla_kv_store_fp8_cast(
        k_nope=k_nope,
        k_rope=k_rope,
        loc=loc,
        kv_buffer=dst_buffer.view(torch.uint8).reshape(-1, NOPE_DIM + ROPE_DIM),
        cp_world_size=world,
        storage="strided_rows",
        rank=rank,
    )
    # _write_mla_kv_buffer returns nothing
    return out if isinstance(out, FallbackReason) else None


# A DFLASH MLA draft's block under decode context parallelism (a target-verify forward of the draft, on the
# triton draft backend): forward_absorb_rocm_prepare rotates q_pe and k_pe in place (aiter's RoPE, a launch
# of 20 us at these sizes), and forward_absorb_rocm_core concatenates q and the key window (a launch each)
# around the KV write. The two routes below make that one op call: the first has prepare leave the rotation,
# the second, around the core, packs q and the key with the rotation applied and runs the core's own steps
# from there. Whatever the first leaves, the second rotates: with the op, or with sglang's rotary_emb before
# sglang's core.
@sglang_route(f"{_ATTN}._applies_rope_in_prepare", versions=_VERSIONS)
def _applies_rope_in_prepare(self, forward_batch):
    """False for the forward whose core the route below restates, which then owes the rotation."""
    if not _core_is_restated(self, forward_batch):
        return FallbackReason.OUT_OF_CONTRACT
    self._aklr_rope_owed = forward_batch
    return False


@sglang_route(f"{_ATTN}.forward_absorb_rocm_core", versions=_VERSIONS, around=True)
def _forward_absorb_rocm_core(
    orig,
    self,
    q_pe,
    k_pe,
    q_nope_out,
    k_nope,
    forward_batch,
    zero_allocator,
    positions,
    topk_indices,
    llama_4_scaling,
    q_nope_unabsorbed=None,
):
    """forward_absorb_rocm_core's aiter DCP decode branch with q and the key window packed by the op: the KV
    write, the rank-local attention, the projected partials' LSE reduce and o_proj are sglang's calls, as
    that branch makes them."""
    owed, self._aklr_rope_owed = getattr(self, "_aklr_rope_owed", None), None
    unabsorbed = _absorb_owed(self, q_nope_out, owed is forward_batch)
    rest = (forward_batch, zero_allocator, positions, topk_indices, llama_4_scaling, q_nope_unabsorbed)
    packs = owed is forward_batch and topk_indices is None and llama_4_scaling is None
    packed = None
    if packs and unabsorbed is not None:
        packed = _packed(self, q_pe, k_pe, None, k_nope, positions, unabsorbed)
    if packed is None and unabsorbed is not None:
        # sglang's torch.bmm, before anything reads the buffer prepare left
        _absorb_late(q_nope_out, *unabsorbed)
    if packed is None and packs:
        packed = _packed(self, q_pe, k_pe, q_nope_out, k_nope, positions)
    if owed is not forward_batch:
        return orig(self, q_pe, k_pe, q_nope_out, k_nope, *rest)
    if packed is None:
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
        return orig(self, q_pe, k_pe, q_nope_out, k_nope, *rest)
    q, k, k_nope_fp8, k_rope_fp8 = packed
    module = sys.modules[_MODULE]
    kv_layer = module.get_kv_layers().layer(self.attn_mqa.layer_id)
    # the key as the pool would cast it itself (two launches), or as sglang hands it
    plain_fp8 = _casts_to_fp8(getattr(kv_layer, "view", None))
    stored = (k_nope_fp8, k_rope_fp8) if plain_fp8 else (k_nope, k[..., NOPE_DIM:])
    kv_layer.store_mla(self.attn_mqa, module.KVWriteLoc.for_batch(forward_batch), *stored)
    attn_output, lse = self.attn_mqa_for_dcp_decode(q, k, k_nope, forward_batch, save_kv_cache=False)
    attn_output = attn_output.view(-1, self.num_local_heads * self.dcp_size, self.kv_lora_rank)
    parallel = module.get_parallel()
    reduced = module.dcp_a2a_lse_reduce(
        dflash_attention(self).dcp_project_partials(attn_output),
        lse.contiguous(),
        parallel.dcp_group,
        is_lse_base_on_e=module.is_mla_dcp_lse_base_on_e(self.current_attention_backend),
        comm_backend=parallel.dcp_comm_backend,
    )
    return self.o_proj(reduced.flatten(1, 2))[0]


# The forward modes in which this process has seen the absorbed queries a draft layer's
# forward_absorb_rocm_prepare returned arrive at the core route above as they left, the rotation owed: where
# the absorption can wait for that route's op.
_ABSORB_SEEN: set = set()
# a DCP replica's key rows, 512 first, per replica: the kernel reads 128 values a row
_KEY_ROWS = WeakTensorKeyDictionary()


@sglang_route(f"{_ATTN}.forward_absorb_rocm_prepare", versions=_VERSIONS, around=True)
def _forward_absorb_rocm_prepare(
    orig,
    self,
    positions,
    hidden_states,
    forward_batch,
    zero_allocator,
    llama_4_scaling=None,
    prev_topk_indices=None,
):
    """forward_absorb_rocm_prepare of a draft layer whose queries every DCP rank computes, for the forward
    whose core the route above restates: its steps as sglang runs them but the queries' absorption
    (torch.bmm on the replica w_kc_qrep), which waits for that route: its op absorbs, rotates and packs in
    one launch (mla_qk_absorb_rope_cat), or the route runs that torch.bmm itself. The first such call of a
    forward mode is sglang's whole, for the core route to learn that what prepare returns reaches it."""
    module = sys.modules[_MODULE]
    if not _absorb_waits(module, self, forward_batch):
        return orig(
            self, positions, hidden_states, forward_batch, zero_allocator, llama_4_scaling, prev_topk_indices
        )
    mode = forward_batch.forward_mode
    if mode not in _ABSORB_SEEN:
        state = orig(
            self, positions, hidden_states, forward_batch, zero_allocator, llama_4_scaling, prev_topk_indices
        )
        if state[2] is not None:
            self._aklr_absorb = (mode, state[2], None, None)
        return state
    q, latent_cache = (
        module.get_attn_tp_context()
        .fetch_qkv_latent()
        .split([self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1)
    )
    q, k_nope = module.fused_qk_rmsnorm_bf16(
        q,
        self.q_a_layernorm.weight,
        self.q_a_layernorm.variance_epsilon,
        latent_cache[..., : self.kv_lora_rank],
        self.kv_a_layernorm.weight,
        self.kv_a_layernorm.variance_epsilon,
    )
    k_nope = k_nope.unsqueeze(1)
    q = module.a16w16_linear(q, self.q_b_proj_qrep_weight).view(
        -1, self.num_local_heads * self.dcp_size, self.qk_head_dim
    )
    q_nope, q_pe, k_pe = dflash_attention(self).split_q_nope_pe(q, latent_cache)
    q_nope_out = q_nope.new_empty((q_nope.shape[0], q_nope.shape[1], self.w_kc_qrep.shape[-1]))
    self._aklr_absorb = (mode, q_nope_out, q_nope, self.w_kc_qrep)
    if dflash_attention(self).applies_rope_in_prepare(forward_batch):
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
    return (
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        None,
        llama_4_scaling,
        None,
    )


def _absorb_waits(module, attn, forward_batch) -> bool:
    """Whether forward_absorb_rocm_prepare takes, for this call, the branches _forward_absorb_rocm_prepare
    restates (the replicated bf16 queries of a layer without an indexer, aiter's fused q and kv norms on
    sglang's main stream, the absorption its buffered torch.bmm) and the core is the one the core route
    restates."""
    from sglang.srt.model_executor.runner import get_is_capture_mode

    replica, rocm = attn.w_kc_qrep, mla_rocm_module(module)
    return bool(
        attn.is_dcp_q_replicate_phase(forward_batch)
        and not attn.use_deep_gemm_bmm
        and replica is not None
        and attn.q_b_proj_qrep_weight is not None
        and dflash_attention(attn).mono_pre is None
        and attn.q_lora_rank is not None
        and not attn.use_dsa
        # the q and kv norms: not forked to a side stream, not a quantized q_b's
        and not (attn.alt_stream is not None and get_is_capture_mode())
        and rocm.use_aiter
        and not (
            rocm.use_aiter_gfx95
            and (attn.q_b_proj.weight.dtype == torch.uint8 or rocm.is_block_scale_fp8(attn.q_b_proj))
        )
        and not module.is_in_tc_piecewise_cuda_graph()
        and replica.dtype == torch.bfloat16
        and replica.dim() == 3
        and replica.is_contiguous()
        and attn.is_dcp_mla_decode_phase(forward_batch)
        and _core_is_restated(attn, forward_batch)
    )


def _absorb_owed(attn, q_nope_out, packs: bool):
    """(queries, replica) where ``q_nope_out`` is a buffer the layer's prepare left unfilled; else None. What
    sglang's own prepare returned arriving here with the rotation owed (``packs``) marks its forward mode;
    a buffer left and not this call's is filled late and its mode forgotten."""
    kept, attn._aklr_absorb = getattr(attn, "_aklr_absorb", None), None
    if kept is None:
        return None
    mode, absorbed, queries, replica = kept
    if queries is None:
        if absorbed is q_nope_out and packs:
            _ABSORB_SEEN.add(mode)
        return None
    if absorbed is q_nope_out:
        return queries, replica
    _ABSORB_SEEN.discard(mode)
    _absorb_late(absorbed, queries, replica)
    return None


def _absorb_late(absorbed, queries, replica) -> None:
    """forward_absorb_rocm_prepare's torch.bmm, into the buffer the layer's prepare returned."""
    torch.bmm(queries.transpose(0, 1), replica, out=absorbed.transpose(0, 1))


def _core_is_restated(attn, forward_batch) -> bool:
    """Whether forward_absorb_rocm_core takes its aiter DCP decode branch for this forward (a target verify,
    a backend that takes q whole) and ends on the project-before-merge reduce with nothing to hand the next
    layer, with interleaved RoPE of this op's sizes from bf16 tables."""
    module = sys.modules[_MODULE]
    rotary = attn.rotary_emb
    return bool(
        mla_rocm_module(module).use_aiter
        and attn.dcp_size > 1
        and forward_batch.forward_mode.is_target_verify()
        and attn.current_attention_backend not in module.FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and rotary is not None
        and not rotary.is_neox_style
        and all(_table(getattr(rotary, name, None)) is not None for name in ("cos_cache", "sin_cache"))
        and (attn.kv_lora_rank, attn.qk_rope_head_dim) == (NOPE_DIM, ROPE_DIM)
        and dflash_attention(attn).dcp_project_before_merge()
        and attn.next_skip_topk is None
        and not module.get_in_autotune_dummy_run()
    )


def _casts_to_fp8(pool) -> bool:
    """Whether the KV pool stores a bf16 key by casting it to float8_e4m3fn and scattering the cast
    (MLATokenToKVPool._write_mla_kv_buffer's last branch): no DSA quantization, no cast inside its scatter."""
    return (
        getattr(pool, "dtype", None) == torch.float8_e4m3fn
        and getattr(pool, "use_dsa", None) is False
        and getattr(pool, "dsa_kv_cache_store_fp8", None) is False
        and getattr(pool, "fp8_cast_on_write", None) is False
    )


def _packed(attn, q_pe, k_pe, q_nope_out, k_nope, positions, unabsorbed=None):
    """(q, k, the key's two parts in FP8) from the op, or None where it takes none of this call: other shapes,
    or no kernel serving. With ``unabsorbed`` (the queries before absorption and the replica w_kc_qrep, for
    a q_nope_out its prepare left unfilled), from the op that absorbs them too, on the replica's rows
    turned 512 first: a copy made at its first call with a replica, outside a CUDA graph capture."""
    queries = q_nope_out if unabsorbed is None else unabsorbed[0]
    if not (isinstance(queries, torch.Tensor) and queries.dim() == 3 and q_pe.dim() == 3):
        return None
    tokens = q_pe.shape[0]
    rotary = attn.rotary_emb
    operands = {
        "q_nope": _rows(queries, NOPE_DIM if unabsorbed is None else QUERY_DIM),
        "q_rope": _rows(q_pe, ROPE_DIM),
        "k_nope": _rows(k_nope, NOPE_DIM, tokens),
        "k_rope": _rows(k_pe, ROPE_DIM, tokens),
    }
    if (
        any(t is None for t in operands.values())
        or queries.shape[:2] != q_pe.shape[:2]
        or positions.numel() != tokens
        or positions.dtype != torch.int64
    ):
        return None
    op = mla_qk_rope_cat
    if unabsorbed is not None:
        replica = unabsorbed[1]
        rows = _KEY_ROWS.get(replica)
        if rows is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            rows = _KEY_ROWS[replica] = replica.transpose(1, 2).contiguous()
        operands["w_kc"] = rows
        op = mla_qk_absorb_rope_cat
    packed = op(
        **operands,
        # the heads where sglang's projections left them
        storage="strided_rows",
        positions=positions.reshape(tokens),
        cos_cache=_table(rotary.cos_cache),
        sin_cache=_table(rotary.sin_cache),
        q=q_pe.new_empty((tokens, q_pe.shape[1], NOPE_DIM + ROPE_DIM)),
        k=q_pe.new_empty((tokens, 1, NOPE_DIM + ROPE_DIM)),
    )
    return None if isinstance(packed, FallbackReason) else packed


def _table(cache):
    """aiter's rotary table [positions, 1, 1, pairs] as [positions, pairs]; None for another table."""
    if not (
        isinstance(cache, torch.Tensor)
        and cache.dtype == torch.bfloat16
        and cache.is_contiguous()
        and cache.numel() == cache.shape[0] * (ROPE_DIM // 2)
    ):
        return None
    return cache.view(-1, ROPE_DIM // 2)


def _rows(t, width, tokens=None):
    """t's heads as [heads of every token, 1, width], a view whose rows are evenly apart: [tokens, heads,
    width] bf16 heads that are the columns of dense wider ones (or dense), or, with ``tokens``, one row a
    token as [tokens, width] or [tokens, 1, width]. None for anything else."""
    if (
        not isinstance(t, torch.Tensor)
        or t.dtype != torch.bfloat16
        or t.shape[-1] != width
        or t.stride(-1) != 1
    ):
        return None
    if tokens is not None:
        if t.dim() == 3 and t.shape[:2] == (tokens, 1):
            t = t[:, 0]
        if t.dim() != 2 or t.shape[0] != tokens:
            return None
        t = t.unsqueeze(1)
    if t.dim() != 3:
        return None
    n, heads, _ = t.shape
    if heads > 1 and n > 1 and t.stride(0) != heads * t.stride(1):
        return None
    step = t.stride(1) if heads > 1 else t.stride(0)
    if n * heads > 1 and step < width:
        return None
    return t.as_strided((n * heads, 1, width), (max(step, width), width, 1), t.storage_offset())


@api(DFLASH_COMMIT_STEPS)
def dflash_commit_steps(
    seq_lens_pre, seq_lens_post, commit_lens, track_interval, last_steps=None, track_steps=None
): ...


_WORKER = "sglang.srt.speculative.dflash_worker_v2"


class DflashWorker:
    """sglang 0.5.24's DFlashWorkerV2 as the DFLASH routes read it: what the worker keeps under sglang's private
    names, each read when the route reads it (``dflash_worker``)."""

    def __init__(self, worker):
        self.worker = worker

    @property
    def need_mamba_verify_commit(self):
        """Whether a verify step commits a recurrent target's states."""
        return self.worker._need_mamba_verify_commit

    @property
    def use_commit_metadata(self):
        """Whether sglang's fused commit kernel computes the commit's steps."""
        return self.worker._use_commit_metadata

    @property
    def megakernel_kda(self):
        """The megakernel that commits the states, or None."""
        return self.worker._megakernel_kda

    @property
    def selector_sample(self):
        """The draft's sampler, or None for a greedy draft."""
        return self.worker._selector_sample


def dflash_worker(worker) -> DflashWorker:
    """``worker`` (sglang 0.5.24's DFlashWorkerV2) as the DFLASH routes read it."""
    return DflashWorker(worker)


@sglang_route(
    f"{_WORKER}.DFlashWorkerV2._update_target_mamba_state_after_verify", versions=_VERSIONS, around=True
)
def _update_target_mamba_state_after_verify(
    orig, self, *, batch, seq_lens_pre_verify, seq_lens_post_verify, commit_lens
):
    """_update_target_mamba_state_after_verify where sglang computes the commit's step indices by torch
    calls (its fused kernel off, the batch tracking states, no megakernel commit): the indices from one op
    call, then the backend's commit as sglang calls it. Every other state is sglang's whole."""
    backend = self.target_worker.model_runner.attn_backend
    worker = dflash_worker(self)
    steps = FallbackReason.OUT_OF_CONTRACT
    if (
        worker.need_mamba_verify_commit
        and not worker.use_commit_metadata
        and worker.megakernel_kda is None
        and batch.mamba_track_indices is not None
        and hasattr(backend, "update_mamba_state_after_mtp_verify")
    ):
        steps = dflash_commit_steps(
            seq_lens_pre=seq_lens_pre_verify,
            seq_lens_post=seq_lens_post_verify,
            commit_lens=commit_lens,
            track_interval=sys.modules[_WORKER].mamba_track_grid(batch.tree_cache.page_size),
        )
    if isinstance(steps, FallbackReason):
        return orig(
            self,
            batch=batch,
            seq_lens_pre_verify=seq_lens_pre_verify,
            seq_lens_post_verify=seq_lens_post_verify,
            commit_lens=commit_lens,
        )
    last_steps, track_steps = steps
    backend.update_mamba_state_after_mtp_verify(
        last_correct_step_indices=last_steps,
        mamba_track_indices=batch.mamba_track_indices,
        mamba_steps_to_track=track_steps,
        model=self.target_worker.model_runner.model,
        req_pool_indices=batch.req_pool_indices[: commit_lens.shape[0]],
    )
    return None


@api(DFLASH_CONV_KERNEL_PROJECTION)
def dflash_conv_kernel_projection(hidden_states, weight, coefficients=None): ...


class DflashGroupedConv:
    """sglang 0.5.24's DFlashGroupedConv as its route reads it (``grouped_conv``)."""

    def __init__(self, conv):
        self.conv = conv

    def convolve(self, hidden_states, coefficients, side):
        """The module's convolution of ``hidden_states`` by ``coefficients``, on ``side``."""
        return self.conv._convolve(hidden_states, coefficients, side=side)


def grouped_conv(conv) -> DflashGroupedConv:
    """``conv`` (sglang 0.5.24's DFlashGroupedConv) as its route reads it."""
    return DflashGroupedConv(conv)


@sglang_route("sglang.srt.models.dflash.DFlashGroupedConv.prepare", versions=_VERSIONS)
def _conv_prepare(self, hidden_states):
    """DFlashGroupedConv.prepare with its kernel projection as the op (sglang's linear runs hipBLASLt at this
    shape); the convolution of the input, and the coefficients handed to finish, are the module's own."""
    weight = _plain_bf16_weight(self.kernel_projection)
    if (
        weight is None
        or hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    coefficients = dflash_conv_kernel_projection(hidden_states=hidden_states, weight=weight)
    if isinstance(coefficients, FallbackReason):
        return coefficients
    coefficients = coefficients.reshape(hidden_states.shape[0], 2, self.taps, self.num_groups)
    convolved = grouped_conv(self).convolve(hidden_states, coefficients[..., 0, :, :], side=0)
    return convolved, coefficients[..., 1, :, :]


def _plain_bf16_weight(linear):
    """``linear``'s weight where its forward is UnquantizedLinearMethod.apply on that contiguous bf16 tensor
    without a bias and nothing after it; else None."""
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if (
        type(linear) is not ReplicatedLinear
        or "forward" in vars(linear)
        or type(linear.quant_method) is not UnquantizedLinearMethod
        or linear.bias is not None
        or getattr(linear, "use_intel_amx_backend", False)
        or getattr(linear, "set_lora", False)
        or type(linear.weight.data) is not torch.Tensor
        or linear.weight.dtype != torch.bfloat16
        or not linear.weight.is_contiguous()
    ):
        return None
    return linear.weight


# A DFLASH target verify's greedy pick on the TP ranks' vocabulary shards. sglang 0.5.24 computes each rank's shard
# of the logits, all-gathers the whole rows, casts and softcaps them (LogitsProcessor._get_logits, in the target's
# graph), and the worker takes torch.argmax of them after the replay (DFlashWorkerV2._accept_block). It also has
# the path that leaves the shard on the rank: with defer_verify_gather, which the DFLASH worker sets, _get_logits
# returns the shard where _can_gather_softcap_fused (a float32 shard) or _can_defer_plain_gather (no softcap, and
# SGLANG_DFLASH_DEFER_PLAIN_GATHER) says so, and the worker then asks _can_skip_verify_logits: a plain greedy step
# takes LogitsProcessor.deferred_argmax of the shard, any other finish_deferred_gather, sglang's whole gather. A
# softcapped bf16 shard (Kimi-K3.1's) passes neither test. The three routes below put it on that path. The first
# answers _can_defer_plain_gather, and where it leaves the shard it picks the rows' tokens there, in the graph that
# made the shard: the rank's best of each row, the TP group's all-gather of them, the ranks' best. The second,
# deferred_argmax, hands those tokens over for that shard (and picks them itself for a shard it has none of). The
# third only says why a step is not plain greedy. AKLR_DISABLE=dflash_shard_argmax@1.0 leaves sglang's gather at
# every step.
_LOGITS = "sglang.srt.layers.logits_processor.LogitsProcessor"
_LOGGER = logging.getLogger(__name__)
# float32 a row a rank sends through the all-gather: 16 bytes, which aiter's custom all-gather takes at every row
# count (sglang's own 8 a row are no multiple of 16 bytes at an odd one, and go by the group's host path there)
_PAIR = 4
# each (device, softcap)'s score table: sglang's own float32 of every bf16 bit pattern
_SCORE_TABLES: dict[tuple, torch.Tensor] = {}
# the tokens picked where a shard was left on its rank, by the shard's address: (the shard, weakly; its rows'
# tokens). A graph's shard lives as long as the graph, and its tokens are each replay's; any other dies with its
# step, and a dead shard's tokens are nobody's
_PICKED: dict[int, tuple] = {}
_SAID: set = set()


@api(DFLASH_SHARD_ARGMAX)
def dflash_shard_argmax(logits, score_table, valid_width=MAX_COLUMNS - 1, col_offset=0, out=None): ...


@api(DFLASH_ARGMAX_PICK)
def dflash_argmax_pick(gathered, token_ids=None): ...


def _say(line: str, *args) -> None:
    """One warning each distinct line: shown at any sglang log level."""
    if (line, args) not in _SAID:
        _SAID.add((line, args))
        _LOGGER.warning(line, *args)


def _score_table(softcap, device):
    """The float32 the served path makes of every bf16 bit pattern, at the pattern as an unsigned index: sglang's
    own kernel of that path over the 65536 of them (softcap_to_float32_logits, as _copy_logits_to_buffer calls it
    on the gathered rows; cast_to_float32_logits without a softcap). One launch a device and softcap, outside a
    graph capture; None inside one before that. The softcap is read at each call: another value is another
    table."""
    key = (device, softcap)
    table = _SCORE_TABLES.get(key)
    if table is None and not torch.cuda.is_current_stream_capturing():
        from sglang.kernels.ops.activation.softcap import cast_to_float32_logits, softcap_to_float32_logits

        patterns = torch.arange(SCORE_TABLE_SIZE, dtype=torch.int32, device=device)
        # the pattern as the int16 that holds it
        patterns = torch.where(patterns < SCORE_TABLE_SIZE // 2, patterns, patterns - SCORE_TABLE_SIZE)
        patterns = patterns.to(torch.int16).view(torch.bfloat16).view(1, SCORE_TABLE_SIZE)
        table = torch.empty((1, SCORE_TABLE_SIZE), dtype=torch.float32, device=device)
        if softcap is None:
            cast_to_float32_logits(patterns, table)
        else:
            softcap_to_float32_logits(patterns, softcap, table)
        table = _SCORE_TABLES[key] = table.view(SCORE_TABLE_SIZE)
    return table


def _own_columns(processor, logits):
    """(valid_width, col_offset) of this rank's shard, as LogitsProcessor.deferred_local_argmax takes them."""
    from sglang.srt.runtime_context import get_parallel

    width = logits.shape[1]
    offset = get_parallel().tp_group.rank_in_group * width
    return max(0, min(width, processor.vocab_size - offset)), offset


def _is_bf16_shard(logits) -> bool:
    return logits.dim() == 2 and logits.dtype == torch.bfloat16 and logits.is_contiguous() and logits.is_cuda


def _gather_stays(processor, logits, local_hidden_states, lm_head, logits_metadata):
    """Why a target verify's logits are gathered as sglang gathers them, or None: sglang's own conditions of
    _can_defer_plain_gather but its switch and the softcap, a bf16 shard only, the ranks' shards the vocabulary
    in rank order, and dflash_shard_argmax serving the rows. All but the op's answer is what every rank has
    alike; the op's is alike wherever the ranks load the same schemas."""
    from sglang.srt.runtime_context import get_parallel

    module = sys.modules[type(processor).__module__]
    if (
        not processor.do_tensor_parallel_all_gather
        or processor.use_attn_tp_group
        or processor.do_tensor_parallel_all_gather_dp_attn
    ):
        return "the logits are not gathered over the TP group alone"
    if getattr(module, "_is_npu", False) or getattr(module, "_is_cpu", False) or not logits.is_cuda:
        return "not a GPU"
    if not _is_bf16_shard(logits):
        return "the shard's logits are not a contiguous bf16 matrix"
    if processor._can_use_tp_lm_head_all_to_all(logits, local_hidden_states, lm_head, logits_metadata):
        return "the lm head's all-to-all carries the logits"
    group, (rows, width) = get_parallel().tp_group, logits.shape
    head = getattr(lm_head, "base_layer", lm_head)
    start = getattr(getattr(head, "shard_indices", None), "org_vocab_start_index", None)
    if getattr(head, "tp_size", None) != group.world_size or start != group.rank_in_group * width:
        return "the head's shards are not the ranks' in order"
    if width * group.world_size < processor.vocab_size or width * group.world_size >= MAX_COLUMNS:
        return "the shards do not cover the vocabulary, or it is past 2^24 tokens"
    table = _score_table(processor.final_logit_softcapping or None, logits.device)
    if table is None:
        return "first reached inside a graph capture: the score table is made outside one"
    valid, offset = _own_columns(processor, logits)
    reason = dflash_shard_argmax.fallback_reason(logits, table, valid_width=valid, col_offset=offset)
    # a Point not warmed is served from its first call outside a capture on: the pick below, in sglang's own
    # forward before it captures a graph
    if reason not in (None, FallbackReason.NOT_WARMED):
        return f"dflash_shard_argmax@1.0 does not serve {rows} rows ({reason.value})"
    return None


def _pick(processor, logits):
    """The rows' greedy tokens of a bf16 shard, int64 [rows]: the rank's best of each row (dflash_shard_argmax, the
    scores from the served path's table), the TP group's all-gather of them at 16 bytes a row, the ranks' best
    (dflash_argmax_pick): torch.argmax of the whole softcapped rows, a NaN and equal scores included. A rank
    whose dispatcher declines a call runs sglang's lines for it, with the same payload: the ranks need not
    agree. None where the shard's op is off, which it is on every rank alike."""
    from sglang.srt.runtime_context import get_parallel

    group, rows = get_parallel().tp_group, logits.shape[0]
    table = _score_table(processor.final_logit_softcapping or None, logits.device)
    local = FallbackReason.NOT_WARMED  # no table yet: a first call inside a graph capture
    if table is not None:
        valid, offset = _own_columns(processor, logits)
        local = dflash_shard_argmax(logits, table, valid_width=valid, col_offset=offset)
        if local in (FallbackReason.DISABLED, FallbackReason.NO_SCHEMA):
            return None
    if isinstance(local, FallbackReason):
        # sglang's kernel of the shard: its (score, token) of each row, widened to the payload
        pairs = processor.deferred_local_argmax(logits)
        local = torch.zeros((rows, _PAIR), dtype=torch.float32, device=logits.device)
        local[:, :2] = pairs
    gathered = torch.empty((group.world_size, rows, _PAIR), dtype=torch.float32, device=logits.device)
    group.all_gather_into_tensor(gathered.view(-1, _PAIR), local)
    tokens = dflash_argmax_pick(gathered)
    if isinstance(tokens, FallbackReason):
        best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
        tokens = gathered[..., 1].gather(0, best_rank).squeeze(0).long()
    return tokens


@sglang_route(f"{_LOGITS}._can_defer_plain_gather", versions=_VERSIONS, around=True)
def _can_defer_plain_gather(orig, self, logits, local_hidden_states, lm_head, logits_metadata):
    """Whether a target verify leaves its vocabulary shard for the worker (_get_logits asks only then, with
    defer_verify_gather set): sglang's own answer where it is yes; else yes for a shard ``_gather_stays`` has
    nothing against, whose rows' tokens are then picked here, where _get_logits would gather: in the target's
    graph when it is captured or replayed, so that the worker's deferred_argmax launches nothing. One line the
    first time a shard stays, and one each reason the gather does."""
    if orig(self, logits, local_hidden_states, lm_head, logits_metadata):
        return True
    why = _gather_stays(self, logits, local_hidden_states, lm_head, logits_metadata)
    if why is None:
        tokens = _pick(self, logits)
        if tokens is None:
            why = "dflash_shard_argmax@1.0 is off"
        else:
            for address in [a for a, (shard, _) in _PICKED.items() if shard() is None]:
                del _PICKED[address]
            _PICKED[logits.data_ptr()] = (weakref.ref(logits), tokens)
    if why is None:
        _say("aklr dflash verify argmax: the verify logits stay on the TP ranks' shards")
    else:
        _say("aklr dflash verify argmax: sglang gathers the verify logits: %s", why)
    return why is None


@sglang_route(f"{_LOGITS}.deferred_argmax", versions=_VERSIONS, around=True)
def _deferred_argmax(orig, self, logits):
    """LogitsProcessor.deferred_argmax of a bf16 shard: the tokens picked where the shard was left on its rank
    (the rows asked for are the shard's first: a replayed graph's shard is handed over by its step's rows), else
    ``_pick``'s here. sglang's whole function for another shard, and where the op is off."""
    if not _is_bf16_shard(logits):
        return orig(self, logits)
    shard, tokens = _PICKED.get(logits.data_ptr(), (None, None))
    # a live shard at this address is this one: nothing else can be there while it lives
    if shard is not None and (shard := shard()) is not None:
        if shard.shape[1] == logits.shape[1] and logits.shape[0] <= shard.shape[0]:
            return tokens[: logits.shape[0]]
    tokens = _pick(self, logits)
    return orig(self, logits) if tokens is None else tokens


def _not_plain_greedy(worker, batch, sampling_info) -> str:
    """What of a verify step DFlashWorkerV2._can_skip_verify_logits (sglang 0.5.24) reads keeps its logits."""
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    reasons = {
        "a sampled draft": dflash_worker(worker).selector_sample is not None,
        "a grammar": batch.has_grammar,
        "logprobs": batch.return_logprob,
        "sampling": sampling_info is not None and not sampling_info.is_all_greedy,
        "a logit processor": getattr(sampling_info, "has_custom_logit_processor", False),
        "penalties": getattr(sampling_info, "acc_linear_penalties", None) is not None
        or (penalizer is not None and penalizer.is_required),
        "a grammar mask": getattr(sampling_info, "grammar_mask", None) is not None,
        "a logit bias": getattr(sampling_info, "logit_bias", None) is not None,
        "a sampling mask": getattr(sampling_info, "sampling_mask_batch_indices", None) is not None,
    }
    return ", ".join(name for name, held in reasons.items() if held) or "sglang's own reason"


@sglang_route(f"{_WORKER}.DFlashWorkerV2._can_skip_verify_logits", versions=_VERSIONS, around=True)
def _can_skip_verify_logits(orig, self, batch, sampling_info):
    """sglang's own answer, unchanged. Where it is no, the step is not plain greedy and sglang gathers the shards
    into the whole logits (finish_deferred_gather): one line each distinct reason."""
    skips = orig(self, batch, sampling_info)
    if not skips:
        _say(
            "aklr dflash verify argmax: a step is not plain greedy (%s): sglang gathers its logits",
            _not_plain_greedy(self, batch, sampling_info),
        )
    return skips


# ------------------------- a DFLASH2 draft's candidates: each rank's top-k of its shard, one all-gather, the pick


@api(DFLASH_SHARD_TOPK)
def dflash_shard_topk(logits, col_offset=0, out=None): ...


class SglangDflash:
    """sglang 0.5.24's dflash module's private functions the candidates route calls, each looked up when the
    route calls it (``sglang_dflash``)."""

    def project_candidate_logits(self, hidden, lm_head, num_org, use_quant_head):
        """sglang's head GEMM of the rank's vocabulary shard."""
        return sys.modules[_DFLASH]._project_candidate_logits(
            hidden, lm_head, num_org=num_org, use_quant_head=use_quant_head
        )

    def radix_topk(self, logits, k):
        """sglang's top-k of a shard's logits: (values, ids)."""
        return sys.modules[_DFLASH]._radix_topk(logits, k)


_SGLANG_DFLASH = SglangDflash()


def sglang_dflash() -> SglangDflash:
    """sglang 0.5.24's dflash module's private functions the candidates route calls."""
    return _SGLANG_DFLASH


@api(DFLASH_TOPK_PICK)
def dflash_topk_pick(gathered, token_ids=None, values=None): ...


def _candidates_stay(lm_head, group, with_partition):
    """Why sglang's own candidate_topk takes a call, or None: what every rank has alike."""
    weight = getattr(lm_head, "weight", None)
    if with_partition:
        return "the call asks for the vocabulary's partition (lse)"
    if group.world_size == 1:
        return "one rank: nothing is gathered"
    if getattr(lm_head, "quant_method", None) is not None and sys.modules[
        _DFLASH
    ].should_apply_lm_head_quant_method(lm_head, lm_head.quant_method):
        return "the head is quantized"
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        return "the head is not a bf16 GPU matrix"
    return None


@sglang_route(f"{_DFLASH}.candidate_topk", versions=_VERSIONS, around=True)
def _candidate_topk(orig, hidden, lm_head, k, *, with_partition=False):
    """candidate_topk (sglang 0.5.24) of a vocabulary-sharded bf16 head: sglang's own head GEMM of the rank's
    shard, dflash_shard_topk of it (each row's k first, the order of equal logits the lower token first, as a
    float32 (value, token) row), one all-gather of those rows over the head's group (float32: aiter's custom
    all-gather, where sglang gathers the values and the int64 ids in two, the ids by NCCL), dflash_topk_pick of
    them. The same candidates as sglang's but for the order of equal logits, which torch.topk leaves open; no
    partition. A rank whose dispatcher declines an op runs sglang's lines for it with the same payload: the ranks
    need not agree. sglang's whole function for anything _candidates_stay names; one line each distinct outcome."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.attn_tp_group if getattr(lm_head, "use_attn_tp_group", False) else parallel.tp_group
    rows = hidden.shape[0]
    why = _candidates_stay(lm_head, group, with_partition)
    if why is not None:
        _say("aklr dflash candidates: sglang's candidate_topk takes %d rows, top %d: %s", rows, k, why)
        return orig(hidden, lm_head, k, with_partition=with_partition)
    module = sglang_dflash()
    shards = lm_head.shard_indices
    start = int(shards.org_vocab_start_index)
    logits = module.project_candidate_logits(
        hidden, lm_head, num_org=int(shards.num_org_elements), use_quant_head=False
    )
    local = torch.empty((rows, k, 2), dtype=torch.float32, device=logits.device)
    shard = dflash_shard_topk(logits, col_offset=start, out=local)
    shard = shard.value if isinstance(shard, FallbackReason) else "served"
    if shard != "served":
        # sglang's top-k of the shard, in the payload every rank sends
        values, ids = module.radix_topk(logits, k)
        local[..., 0], local[..., 1] = values, ids + start
    gathered = torch.empty((group.world_size, rows, k, 2), dtype=torch.float32, device=logits.device)
    group.all_gather_into_tensor(gathered.view(-1, 2 * k), local.view(rows, 2 * k))
    picked = dflash_topk_pick(gathered)
    pick = picked.value if isinstance(picked, FallbackReason) else "served"
    if pick == "served":
        ids, values = picked
    else:
        # sglang's lines after its gathers: torch.topk of the ranks' values, the gather of their tokens
        row_major = gathered.permute(1, 0, 2, 3).reshape(rows, -1, 2)
        values, chosen = torch.topk(row_major[..., 0], k, dim=-1)
        ids = row_major[..., 1].gather(-1, chosen).long()
    _say(
        "aklr dflash candidates: %d rows, %d columns a rank, top %d: dflash_shard_topk %s, dflash_topk_pick %s",
        rows,
        logits.shape[1],
        k,
        shard,
        pick,
    )
    return ids, values, None
