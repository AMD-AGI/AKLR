# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on gfx950 (SGLANG_USE_AITER=1, SGLANG_AITER_K3_OPT=1, AITER_SITUV2_A8W4=1, no alt
stream, k3_ar_fusion off) for a Kimi-K3 MoE layer from o_proj on in a DSpark verify step, call for call as
its decode CUDA graph holds them: o_proj (RowParallelLinear without its sum), the layer boundary's sum of the
attention's output, the bank's MLP-side read (attn_res_hip with the pending output folded in),
KimiK3MoE._forward_fused's single-collective branch (kimi_k3_latent_moe's baseline, then the one sum of the
latent and shared partials), the latent RMSNorm, the up projection and the three-way tail add. The group's
sums take CustomAllreduce's copy-in path: sglang registers the graph's buffers after its capture, which the
bench's capture does not."""

from unittest import mock

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline
from aklr.plugins.sglang.layers.dsa_indexer.baseline import replicated_linear
from aklr.plugins.sglang.models.kimi_k3.baseline import KimiK3LatentMoeBaseline

__all__ = ["Kimik3KdaFrontBaseline", "Kimik3MlaFrontBaseline", "Kimik3PostAttnBaseline"]


def _held(tensor, name, make):
    """``make()``, made once per tensor as sglang holds it from the weights' loading on."""
    held = getattr(tensor, name, None)
    if held is None:
        held = make()
        setattr(tensor, name, held)
    return held


class Kimik3PostAttnBaseline(DistOpBaseline):
    _comm = None

    def setup(self):
        """What sglang 0.5.23 sets up on gfx950 before the first step: the small-batch MoE sort
        AiterRunnerCore patches into aiter (process-wide, as sglang's), and with more than one rank its TP
        group's custom all-reduce, aiter's CustomAllreduce over a gloo group of the ranks (GroupCoordinator's
        ca_comm). CustomAllreduce trades its IPC handles through the default store, which it takes to be a
        TCPStore (sglang's is): it gets one of the group's, rank 0 hosting it."""
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

        apply_aiter_small_moe_sort_patch()
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size == 1:
            return
        store = (
            dist.TCPStore("127.0.0.1", 0, world_size, is_master=True, wait_for_workers=False)
            if rank == 0
            else None
        )
        port = [store.port if store else None]
        dist.broadcast_object_list(port)
        store = store or dist.TCPStore("127.0.0.1", port[0], world_size, is_master=False)
        device = torch.device("cuda", torch.cuda.current_device())
        group = dist.new_group(backend="gloo")
        with mock.patch.object(dist.distributed_c10d, "_get_default_store", return_value=store):
            self._comm = CustomAllreduce(group=group, device=device)

    def teardown(self):
        """Frees the custom all-reduce's buffers; aiter keeps the MoE sort patch, as sglang does."""
        if self._comm is not None:
            self._comm.close()
            self._comm = None

    def _all_reduce(self, partial, tp_size):
        """The group's sum of ``partial``: GroupCoordinator.all_reduce's custom all-reduce."""
        if tp_size == 1:
            return partial
        if self._comm is None or not self._comm.should_custom_ar(partial):
            raise NotImplementedError("sglang sums the group on RCCL here")
        return self._comm.custom_all_reduce(partial)

    def baseline(
        self,
        *,
        core,
        prefix,
        bank,
        o_weight,
        res_proj_weight,
        res_norm_weight,
        post_norm_weight,
        router_weight,
        correction_bias,
        latent_down_weight,
        shared_gate_up_weight,
        shared_down_weight,
        w1,
        w1_scale,
        w2,
        w2_scale,
        latent_norm_weight,
        latent_up_weight,
        topk=16,
        tp_size=1,
        n_blocks=8,
        new_block=False,
        eps=1e-5,
        out=None,
    ):
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip
        from sglang.srt.layers import layernorm
        from sglang.srt.models import kimi_k3

        rows, model_dim = prefix.shape
        latent_dim = latent_down_weight.shape[0]
        attention = self._all_reduce(replicated_linear(core, o_weight), tp_size)
        # get_cw's product, which sglang caches on the projection
        score_weight = _held(
            res_proj_weight, "_aklr_score_weight", lambda: res_norm_weight.float() * res_proj_weight.float()
        )
        x = torch.empty_like(prefix)
        if new_block:  # the attention side banked the stream: the attention's output is the whole prefix
            stream = attention
            attn_res_hip(stream, bank, score_weight, post_norm_weight, x, n_blocks, eps, eps)
        else:
            stream = torch.empty_like(prefix)
            attn_res_hip(
                prefix,
                bank,
                score_weight,
                post_norm_weight,
                x,
                n_blocks,
                eps,
                eps,
                addend=attention,
                prefix_out=stream,
            )
        # _merge_front_weights' one weight, of which sglang's three are views
        front_weight = _held(
            router_weight,
            "_aklr_front_weight",
            lambda: torch.cat([shared_gate_up_weight, router_weight, latent_down_weight]),
        )
        partials = x.new_empty(rows * (latent_dim + model_dim))
        KimiK3LatentMoeBaseline().baseline(
            hidden_states=x,
            front_weight=front_weight,
            correction_bias=correction_bias,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            shared_w2=shared_down_weight,
            topk=topk,
            latent=partials[: rows * latent_dim].view(rows, latent_dim),
            shared=partials[rows * latent_dim :].view(rows, model_dim),
        )
        sums = self._all_reduce(partials, tp_size)
        latent = layernorm.rms_norm(sums[: rows * latent_dim].view(rows, latent_dim), latent_norm_weight, eps)
        up = replicated_linear(latent, latent_up_weight)
        shared = sums[rows * latent_dim :].view(rows, model_dim)
        return {"out": kimi_k3._add3(up, shared, stream, prefetch_bc=True)}


class Kimik3KdaFrontBaseline(OpBaseline):
    def baseline(
        self,
        *,
        prefix,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        qkvg_weight,
        bfa_weight,
        fb_weight,
        conv_weight,
        conv_state,
        cache_indices,
        conv_window,
        window_indices,
        a_log,
        dt_bias,
        ssm_state,
        ring_v,
        ring_k,
        ring_g,
        ring_beta,
        onorm_weight,
        n_blocks=8,
        write_bank=False,
        eps=1e-5,
        scale=128**-0.5,
        lower_bound=-5.0,
        core=None,
    ):
        """sglang 0.5.23's calls for a KDA layer up to o_proj in a DSpark verify step in ring mode, as its decode
        CUDA graph holds them on gfx950 with this checkpoint (the in-projection unmerged, no alt stream): the
        attention boundary's read (attn_res_hip), KimiK3DeltaAttention.forward_qkvbfg_fused's three projections
        (the unquantized linear's apply, then the tiny GEMM twice), KDAAttnBackend._forward_target_verify's
        convolution and gated delta rule, each a Triton launch, and the gated output norm."""
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip
        from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )
        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        rows, heads = prefix.shape[0], a_log.shape[0]
        steps, proj = conv_window.shape[1], fb_weight.shape[0]
        width = proj // heads
        requests = rows // steps
        score_weight = _held(
            res_proj_weight, "_aklr_score_weight", lambda: res_norm_weight.float() * res_proj_weight.float()
        )
        x = torch.empty_like(prefix)
        attn_res_hip(
            prefix, bank, score_weight, in_norm_weight, x, n_blocks, eps, eps, write_prefix=write_bank
        )
        fused = replicated_linear(x, qkvg_weight)
        mixed, gate = torch.split(fused, (3 * proj, proj), dim=-1)
        bfa = kimi_k3_tiny_gemm(x, bfa_weight)
        a = kimi_k3_tiny_gemm(bfa[..., :width], fb_weight)
        a = a.unflatten(-1, (-1, width)).unsqueeze(0)
        b = bfa[..., width : width + heads].unsqueeze(0)
        convolved = causal_conv1d_update(
            mixed.view(requests, steps, -1).transpose(1, 2),
            conv_state.transpose(-1, -2),
            conv_weight,
            None,
            activation="silu",
            conv_state_indices=cache_indices,
            intermediate_conv_window=conv_window.transpose(-1, -2),
            intermediate_state_indices=window_indices,
        )
        q, k, v = (
            c.unflatten(-1, (-1, width)).unsqueeze(0)
            for c in convolved.transpose(1, 2).reshape(rows, -1).split([proj, proj, proj], dim=-1)
        )
        # each request's tokens, a row after another: the verify step's query starts
        starts = _held(
            cache_indices,
            f"_aklr_starts_{steps}",
            lambda: torch.arange(0, rows + 1, steps, dtype=torch.int32, device=prefix.device),
        )
        out = fused_sigmoid_gating_delta_rule_update(
            A_log=a_log.view(1, 1, heads, 1),
            a=a,
            dt_bias=dt_bias.reshape(-1),
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=ssm_state,
            initial_state_indices=cache_indices,
            cu_seqlens=starts,
            use_qk_l2norm_in_kernel=True,
            is_kda=True,
            disable_state_update=True,
            intermediate_states_buffer=None,
            intermediate_state_indices=window_indices,
            cache_steps=steps,
            retrieve_parent_token=None,
            lower_bound=lower_bound,
            cache_ring=True,
            replayssm_rawv=ring_v,
            replayssm_rawk=ring_k,
            replayssm_g=ring_g,
            replayssm_beta=ring_beta,
        )
        normed = rms_norm_gated(
            out, gate.unflatten(-1, (-1, width)), onorm_weight, None, activation="sigmoid", eps=eps
        )
        return {"core": normed.squeeze(0).flatten(-2)}


def _fused_qk_rmsnorm(q, q_weight, k, k_weight, eps):
    """forward_mla_rocm's fused_qk_rmsnorm_bf16 on aiter: the q_a and kv_a norms in one launch."""
    try:
        from aiter.ops.enum import QuantType
        from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm
    except ImportError:
        from aiter.ops.fused_qk_norm_rope_cache_quant import fused_qk_rmsnorm

        return fused_qk_rmsnorm(q, q_weight, eps, k, k_weight, eps)
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    fused_qk_rmsnorm(
        q_out_quantized=q_out,
        k_out=k_out,
        q=q,
        q_weight=q_weight,
        q_epsilon=eps,
        k=k,
        k_weight=k_weight,
        k_epsilon=eps,
        quant_type=QuantType.No,
    )
    return q_out, k_out


def _replicated(tensor, name, tp_size):
    """The group's ``tensor`` stacked in rank order, as sglang holds the replicated query's weights (q_b_proj_qrep,
    w_kc_qrep) from their loading on: gathered once per tensor."""

    def gather():
        parts = [torch.empty_like(tensor) for _ in range(tp_size)]
        dist.all_gather(parts, tensor.contiguous())
        return torch.cat(parts)

    return _held(tensor, name, gather) if tp_size > 1 else tensor


class Kimik3MlaFrontBaseline(DistOpBaseline):
    def baseline(
        self,
        *,
        prefix,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        qkv_a_weight,
        q_a_norm_weight,
        kv_a_norm_weight,
        q_b_weight,
        kc_weight,
        g_weight,
        n_blocks=8,
        write_bank=False,
        tp_size=1,
        eps=1e-5,
        q_packed=None,
        k_nope8=None,
        k_pe8=None,
        gate=None,
    ):
        """sglang 0.5.23's calls for a Kimi-K3 MLA layer's front in a DSpark verify step under decode context
        parallelism with the query replicated, as its decode CUDA graph holds them on gfx950: the attention
        boundary's read (attn_res_hip), fused_qkv_a and g_proj (the unquantized linear's apply), forward_absorb_
        rocm_prepare's fused q_a / kv_a norm, q_b over every head (q_b_proj_qrep_weight) and the absorb's bmm
        (w_kc_qrep), then the verify's query: the absorbed query and rope concatenated, cast to float8_e4m3fn and its
        heads repeated to the kernel's (_forward_verify_asm_cprr); and the KV write's casts of its rows."""
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

        rows = prefix.shape[0]
        heads, kv_lora, nope = kc_weight.shape
        q_lora = q_a_norm_weight.shape[0]
        fp8 = torch.float8_e4m3fn
        score_weight = _held(
            res_proj_weight, "_aklr_score_weight", lambda: res_norm_weight.float() * res_proj_weight.float()
        )
        q_b_qrep = _replicated(q_b_weight, "_aklr_q_b_qrep", tp_size)
        # w_kc_qrep: [every head, nope, kv_lora]
        kc_qrep = _held(
            kc_weight,
            "_aklr_w_kc_qrep",
            lambda: _replicated(kc_weight, "_aklr_kc_group", tp_size).transpose(1, 2),
        )
        x = torch.empty_like(prefix)
        attn_res_hip(
            prefix, bank, score_weight, in_norm_weight, x, n_blocks, eps, eps, write_prefix=write_bank
        )
        latent = replicated_linear(x, qkv_a_weight)
        gate_out = replicated_linear(x, g_weight)
        q_lat, k_nope = _fused_qk_rmsnorm(
            latent[:, :q_lora], q_a_norm_weight, latent[:, q_lora : q_lora + kv_lora], kv_a_norm_weight, eps
        )
        q = torch.nn.functional.linear(q_lat, q_b_qrep).view(rows, heads * tp_size, -1)
        q_nope, q_pe = q[..., :nope], q[..., nope:]
        absorbed = torch.bmm(q_nope.transpose(0, 1), kc_qrep).transpose(0, 1)
        packed = torch.cat([absorbed, q_pe], dim=-1).view(rows, -1).to(fp8).view(rows, heads * tp_size, -1)
        kernel_heads = q_packed.shape[1]
        reps = -(-kernel_heads // packed.shape[1])
        return {
            "q_packed": packed.repeat(1, reps, 1)[:, :kernel_heads, :].contiguous(),
            "k_nope8": k_nope.to(fp8),
            "k_pe8": latent[:, q_lora + kv_lora :].to(fp8),
            "gate": gate_out,
        }
