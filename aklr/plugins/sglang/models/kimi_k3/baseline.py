# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on gfx950 for Kimi-K3.

kimi_k3_latent_moe: on aiter, KimiK3MoE._forward_fused_hip up to its
all-reduce, on one stream: the merged front GEMM (_k3_bf16_gemm), the shared experts'
SituAndMul and down GEMM into their slice, then TopK (aiter's biased_grouped_topk on the bf16
logits and the bias cast to bf16, as select_experts hands them) and FusedMoE on aiter's runner
(fused_moe at per_1x32, Situv2 with the gate and up rows interleaved on the experts sglang shuffled
for it and apart otherwise, the activations in MXFP8 under AITER_SITUV2_A8W4=1, sglang's Kimi-K3
environment), on the latent input as the front's column slice (on that path sglang no longer
copies it dense: _moe_front_needs_dense_bf16; the A8W4 grouped GEMMs of _forward_routed_a8w4 take
only a dense one).

kimi_k3_mla_vc_output_gate: rocm_absorb_v_bmm's bf16 torch.bmm into a (tokens, heads, dim)
buffer, flattened, then the o_proj wrapper's fused mla_output_gate (x * sigmoid(gate) where it
does not cover the shapes).

kimi_k3_mla_prefill_gate: forward_extend's extend_attention_fwd on a zero prefix, which casts
Q, K and V to FP8 for Kimi-K3's shapes on gfx950 (SGLANG_TRITON_FP8_PREFILL_ATTN, on by
default), then the fused output gate.

kimi_k3_dcp_verify_exchange: the asm cp round-robin verify's two masked_fill_s of the empty
shards (_forward_verify_dcp), then dcp_a2a_lse_reduce on the DCP group (pack, the group's
all-to-all on its pynccl communicator, LSE combine); gated, the o_proj wrapper's fused
mla_output_gate on the merged values."""

import functools

import torch

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline

__all__ = [
    "KimiK3DcpVerifyExchangeBaseline",
    "KimiK3LatentMoeBaseline",
    "KimiK3MlaPrefillGateBaseline",
    "KimiK3MlaVcOutputGateBaseline",
    "KimiK3MlaVerifyQBaseline",
]


def _check_aiter_path():
    """Raise unless sglang takes the aiter path the baseline replays: it is chosen at import,
    from SGLANG_USE_AITER=1 on gfx950."""
    from sglang.srt.layers.quantization import unquant

    if not (unquant._use_aiter and unquant._is_gfx95):
        raise RuntimeError("sglang's aiter path is off: SGLANG_USE_AITER=1 on gfx950")


def _fp4x2(weight):
    """An MXFP4 weight as Mxfp4MoEMethod._apply_aiter hands it to the runner: a
    float4_e2m1fn_x2 view (where torch has the dtype), as shuffled as the weight."""
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return weight
    view = weight.view(torch.float4_e2m1fn_x2)
    view.is_shuffled = getattr(weight, "is_shuffled", False)
    return view


def _experts(z, weights, ids, w1, w1_scale, w2, w2_scale, out):
    """FusedMoE with Mxfp4MoEMethod on aiter's runner (AiterRunnerCore.run) for SiTU: aiter's
    fused_moe into ``out``, at sglang's sorting dispatch policy, the gate mode the experts' layout
    gives (Mxfp4MoEMethod's situ_gate_up_interleaved: INTERLEAVE on the experts it shuffled)."""
    import os

    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode
    from sglang.srt.layers.moe.moe_runner import aiter as runner

    saved = os.environ.get("AITER_SITUV2_A8W4")
    os.environ["AITER_SITUV2_A8W4"] = "1"
    try:
        extra = {"output": out} if runner._aiter_fused_moe_supports_output() else {}
        result = fused_moe(
            z,
            _fp4x2(w1),
            _fp4x2(w2),
            weights,
            ids,
            activation=ActivationType.Situv2,
            quant_type=QuantType.per_1x32,
            w1_scale=w1_scale.view(torch.uint8),
            w2_scale=w2_scale.view(torch.uint8),
            gate_mode=(
                GateMode.INTERLEAVE if getattr(w1, "is_shuffled", False) else GateMode.SEPARATED
            ).value,
            beta=4.0,
            linear_beta=25.0,
            moe_sorting_dispatch_policy=runner._MOE_SORTING_DISPATCH_POLICY,
            **extra,
        )
    finally:
        if saved is None:
            os.environ.pop("AITER_SITUV2_A8W4", None)
        else:
            os.environ["AITER_SITUV2_A8W4"] = saved
    if result.data_ptr() != out.data_ptr():
        out.copy_(result)


@functools.lru_cache(maxsize=64)
def _bias_as(bias_ptr, version, bias, dtype):
    """The bias in the logits' dtype, cast once as TopKConfig.correction_bias_for_dtype caches it."""
    return bias.to(dtype)


class KimiK3LatentMoeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        front_weight,
        correction_bias,
        w1,
        w1_scale,
        w2,
        w2_scale,
        shared_w2,
        topk=16,
        latent=None,
        shared=None,
    ):
        """_forward_fused_hip's single-collective branch (k3_ar_fusion off) before its all-reduce:
        _k3_bf16_gemm, then _forward_shared, then _forward_routed."""
        _check_aiter_path()
        from sglang.srt.layers.activation import SituAndMul
        from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
        from sglang.srt.models import kimi_k3

        m, latent_dim = hidden_states.shape[0], w2.shape[1]
        shared_inter_dim = shared_w2.shape[1]
        n_routed = w1.shape[0]
        if latent is None:
            latent = hidden_states.new_empty((m, latent_dim))
        if shared is None:
            shared = hidden_states.new_empty((m, hidden_states.shape[1]))
        front = kimi_k3._k3_bf16_gemm(hidden_states, front_weight)
        gate_up, logits, z = torch.split(front, (2 * shared_inter_dim, n_routed, latent_dim), dim=-1)
        if m > 1 and not kimi_k3._aiter_k3_opt:
            logits = logits.contiguous()
        kimi_k3._k3_bf16_gemm(SituAndMul(beta=4.0, linear_beta=25.0)(gate_up), shared_w2, out=shared)
        weights, ids = biased_grouped_topk_gpu(
            hidden_states,
            logits,
            _bias_as(correction_bias.data_ptr(), correction_bias._version, correction_bias, logits.dtype),
            topk,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            routed_scaling_factor=1.0,
        )
        _experts(z, weights, ids, w1, w1_scale, w2, w2_scale, latent)
        return {"latent": latent, "shared": shared}


class KimiK3MlaVcOutputGateBaseline(OpBaseline):
    def baseline(self, *, latent, vc_weight, gate, output=None):
        """rocm_absorb_v_bmm on bf16 weights, then the fused output gate."""
        from sglang.kernels.ops.elementwise import mla_output_gate

        tokens, heads = latent.shape[0], latent.shape[1]
        buffer = latent.new_empty((tokens, heads, vc_weight.shape[1]))
        torch.bmm(latent.transpose(0, 1), vc_weight.transpose(1, 2), out=buffer.transpose(0, 1))
        x = buffer.flatten(1, 2)
        if mla_output_gate.covered(x, gate):
            result = mla_output_gate.kimi_k3_mla_output_gate(x, gate)
        else:
            result = x * torch.sigmoid(gate)
        if output is None:
            return {"output": result}
        output.copy_(result)
        return {"output": output}


@functools.cache
def _fp8_pool(device):
    """A one-slot FP8 latent pool: zero-prefix extend reads none of it, its dtype selects the
    FP8 path."""
    pool = torch.zeros((1, 1, 576), dtype=torch.float8_e4m3fn, device=device)
    return pool, pool[..., :512]


class KimiK3MlaPrefillGateBaseline(OpBaseline):
    def baseline(self, *, q, k, v, gate, qo_indptr, sm_scale=192**-0.5, max_seq_len=8192, output=None):
        """extend_attention_fwd with forward_extend's arguments on a zero prefix, then the gate."""
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
        from sglang.kernels.ops.elementwise import mla_output_gate

        tokens, heads = q.shape[0], q.shape[1]
        k_pool, v_pool = _fp8_pool(q.device)
        attention = q.new_empty((tokens, heads, v.shape[-1]))
        no_prefix = torch.zeros_like(qo_indptr)
        extend_attention_fwd(
            q,
            k.contiguous(),
            v.contiguous(),
            attention,
            k_pool,
            v_pool,
            qo_indptr.to(torch.int64),
            no_prefix,
            no_prefix.to(torch.int64),
            None,
            True,
            None,
            max_seq_len,
            1.0,
            1.0,
            sm_scale,
        )
        x = attention.view(tokens, -1)
        if mla_output_gate.covered(x, gate):
            return {"output": mla_output_gate.kimi_k3_mla_output_gate(x, gate)}
        return {"output": x * torch.sigmoid(gate)}


class KimiK3MlaVerifyQBaseline(OpBaseline):
    def baseline(self, *, q_nope, q_pe, q, storage="row_major"):
        """sglang's steps on its [tokens, heads, .] operands: forward_absorb_rocm_core's cat, then
        the aiter backend's cast and, where the kernel's head count is larger, its pad_heads
        (the heads tiled, cut at the count, made dense)."""
        tokens, kernel_heads = q.shape[0], q.shape[1]
        heads = q_nope.shape[0] // tokens
        nope, pe = (t.unflatten(0, (tokens, heads)).squeeze(2) for t in (q_nope, q_pe))
        result = torch.cat([nope, pe], dim=-1).to(torch.float8_e4m3fn)
        if kernel_heads != heads:
            result = result.repeat(1, -(-kernel_heads // heads), 1)[:, :kernel_heads, :].contiguous()
        return {"q": result}


class _DcpGroup:
    """sglang's DCP group as dcp_a2a_lse_reduce reads it: its size, and GroupCoordinator's all-to-all on its
    pynccl communicator."""

    def __init__(self, world_size, comm):
        self.world_size, self.comm = world_size, comm

    def all_to_all_single(self, output, input):  # noqa: A002 (GroupCoordinator's parameter names)
        if self.world_size == 1:
            output.copy_(input)
            return
        with self.comm.change_state(enable=True):
            self.comm.all_to_all_single(output, input)


class KimiK3DcpVerifyExchangeBaseline(DistOpBaseline):
    _comm = None

    def setup(self):
        """What sglang sets up for its DCP group's all-to-all: a pynccl communicator over a gloo group of the
        ranks (GroupCoordinator's pynccl_comm), enabled at each call as sglang's decode graphs enable it."""
        import torch.distributed as dist
        from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

        if dist.get_world_size() == 1:
            return
        device = torch.device("cuda", torch.cuda.current_device())
        self._comm = PyNcclCommunicator(group=dist.new_group(backend="gloo"), device=device)

    def teardown(self):
        self._comm = None

    def baseline(self, *, part, lse, empty, gate=None, tp_size=1, base_e=True, out=None):
        """sglang's masking in place, as its backend masks the verify's outputs (a masked row stays masked),
        dcp_a2a_lse_reduce, then the gate where one is passed."""
        from sglang.kernels.ops.elementwise import mla_output_gate
        from sglang.srt.layers.dcp import dcp_a2a_lse_reduce

        if tp_size > 1 and self._comm is None:
            raise NotImplementedError("sglang's DCP exchange needs its group's communicator")
        part.masked_fill_(empty[:, None, None], 0.0)
        lse.masked_fill_(empty[:, None], -1e30)
        group = _DcpGroup(tp_size, self._comm)
        merged = dcp_a2a_lse_reduce(part, lse, group, is_lse_base_on_e=bool(base_e), comm_backend="a2a")
        if gate is None:
            return {"out": merged}
        x, g = merged.flatten(1), gate.flatten(1)
        if mla_output_gate.covered(x, g):
            return {"out": mla_output_gate.kimi_k3_mla_output_gate(x, g).view(merged.shape)}
        return {"out": (x * torch.sigmoid(g)).view(merged.shape)}
