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

kimi_k3_moe_front_gemm: sglang 1.0.0's _k3_bf16_gemm on the fp32 MoE front: its ROCm routing
(k3_bf16_gemm_hip: aiter's FlyDSL tile where aiter's bf16 GEMM table tunes the shape, which for Kimi-K3.1's
6016 x 7168 front aiter's own table does; none at 129 to 512 rows), else torch.mm into the fp32 output it
allocates (hipBLASLt on ROCm).

kimi_k3_moe_fused_front: what sglang 1.0.0's ROCm decode path runs for the step: its fp32 front GEMM
(kimi_k3_moe_front_gemm's baseline), then situ_and_mul, route_radix4 and the shared down GEMM
(kimi_k3_moe_front_shared's).

kimi_k3_moe_fused_front_sorted: that front, then the sort of the routes aiter's fused_moe makes for its BM = 16
experts (moe_sorting, which also zeroes the experts' output).

kimi_k3_routed_moe_mxfp8: sglang's own gfx950 A8W4 experts, k3_a8w4_moe, on the input its
row-sharded front gathered in MXFP8 (a_mx): aiter's moe_sorting, then its gateup, down and reduce kernels.

kimi_k3_dcp_verify_exchange: the asm cp round-robin verify's two masked_fill_s of the empty
shards (_forward_verify_dcp), then dcp_a2a_lse_reduce on the DCP group (pack, the group's
all-to-all on its pynccl communicator, LSE combine); gated, the o_proj wrapper's fused
mla_output_gate on the merged values."""

import functools

import torch

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline

# the block of the sort aiter's fused_moe makes for its BM = 16 experts
_AITER_SORT_BLOCK = 16

__all__ = [
    "KimiK3DcpVerifyExchangeBaseline",
    "KimiK3LatentMoeBaseline",
    "KimiK3MlaPrefillGateBaseline",
    "KimiK3MlaVcOutputGateBaseline",
    "KimiK3MlaVerifyQBaseline",
    "KimiK3MoeFrontGemmBaseline",
    "KimiK3MoeFrontSharedBaseline",
    "KimiK3MoeFusedFrontBaseline",
    "KimiK3MoeFusedFrontSortedBaseline",
    "KimiK3RoutedMoeMxfp8Baseline",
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


class KimiK3MoeFrontGemmBaseline(OpBaseline):
    def baseline(self, *, x, weight, out_dtype=None, out=None):
        """_k3_bf16_gemm off an fp32 front, into the fp32 output it allocates: k3_bf16_gemm_hip (aiter's FlyDSL
        tile for the shape, by aiter's bf16 GEMM table), and where that declines
        torch.mm(x, weight.t(), out=out, out_dtype=out.dtype)."""
        from sglang.srt.models import kimi_k3

        if out is None:
            out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.float32, device=x.device)
        if not kimi_k3._is_gfx95 or kimi_k3.k3_bf16_gemm_hip(x, weight, out) is None:
            torch.mm(x, weight.t(), out=out, out_dtype=out.dtype)
        return {"out": out}


class KimiK3MoeFrontSharedBaseline(OpBaseline):
    def baseline(
        self,
        *,
        front,
        correction_bias,
        shared_w2,
        shared_out,
        routed_input,
        topk_weights,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
    ):
        """What sglang 1.0.0's _forward_fused_hip runs on its fp32 front output in decode: situ_and_mul on the
        gate and up columns with the latent's bf16 cast riding it (_forward_shared_casting_routed), route_radix4's
        kernel on the router columns (biased_grouped_topk_gpu), then the shared experts' down projection, the
        _k3_bf16_gemm of the SiTU product; here writing the caller's outputs."""
        from sglang.kernels.ops.activation import situ_and_mul
        from sglang.kernels.ops.moe import moe_route_radix4
        from sglang.srt.models import kimi_k3

        si, latent_dim = shared_w2.shape[1], routed_input.shape[-1]
        shared_act = shared_w2.new_empty((front.shape[0], si))
        gate_up, logits, latent = front.split((2 * si, correction_bias.shape[0], latent_dim), dim=-1)
        situ_and_mul(gate_up, shared_act, float(beta), float(linear_beta), (latent, routed_input))
        moe_route_radix4.build().run(
            logits,
            correction_bias,
            topk_weights,
            topk_ids,
            topk_ids.shape[-1],
            float(routed_scaling_factor),
            bool(renormalize),
        )
        down = kimi_k3._k3_bf16_gemm(shared_act, shared_w2, out=shared_out)
        return {
            "shared_out": down if shared_out is None else shared_out,
            "routed_input": routed_input,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
        }


class KimiK3MoeFusedFrontBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        front_weight,
        correction_bias,
        shared_w2,
        routed_input,
        topk_weights,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
        shared_out=None,
    ):
        """What sglang 1.0.0's _forward_fused_hip runs for the step on its ROCm decode path: the fp32 front GEMM
        (_k3_bf16_gemm of the merged front weight), then situ_and_mul, route_radix4 and the shared down GEMM on
        that front; here writing the caller's outputs."""
        front = KimiK3MoeFrontGemmBaseline().baseline(x=x, weight=front_weight)["out"]
        if shared_out is None:
            shared_out = x.new_empty((x.shape[0], shared_w2.shape[0]))
        return KimiK3MoeFrontSharedBaseline().baseline(
            front=front,
            correction_bias=correction_bias,
            shared_w2=shared_w2,
            shared_out=shared_out,
            routed_input=routed_input,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            renormalize=renormalize,
            beta=beta,
            linear_beta=linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )


class KimiK3MoeFusedFrontSortedBaseline(KimiK3MoeFusedFrontBaseline):
    def baseline(
        self,
        *,
        x,
        front_weight,
        correction_bias,
        shared_w2,
        routed_input,
        topk_weights,
        topk_ids,
        moe_out,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
        shared_out=None,
        **_,
    ):
        """sglang 1.0.0's front for the step (KimiK3MoeFusedFrontBaseline), then the sort aiter's fused_moe makes
        of that routing before its first stage where its BM = 16 kernels run the experts, by fused_moe's own call
        (moe_sorting with the aux arrays, accumulating into the output it is handed: one launch below 75 rows,
        two from 75, which also zero that output)."""
        from aiter import fused_moe

        outputs = super().baseline(
            x=x,
            front_weight=front_weight,
            correction_bias=correction_bias,
            shared_w2=shared_w2,
            routed_input=routed_input,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            renormalize=renormalize,
            beta=beta,
            linear_beta=linear_beta,
            routed_scaling_factor=routed_scaling_factor,
            shared_out=shared_out,
        )
        sort = fused_moe.moe_sorting(
            outputs["topk_ids"],
            outputs["topk_weights"],
            correction_bias.shape[0],
            moe_out.shape[1],
            moe_out.dtype,
            _AITER_SORT_BLOCK,
            accumulate=True,
            output_aux=fused_moe.AUX_SORT_OPUS,
            output=moe_out,
        )
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf, m_indices, reverse_sorted = (
            sort[:7]
        )
        return {
            **outputs,
            "moe_out": moe_buf,
            "sorted_token_ids": sorted_ids,
            "sorted_weights": sorted_weights,
            "sorted_expert_ids": sorted_expert_ids,
            "num_valid_ids": num_valid_ids,
            "m_indices": m_indices,
            "reverse_sorted": reverse_sorted,
        }


class KimiK3RoutedMoeMxfp8Baseline(OpBaseline):
    def baseline(
        self,
        *,
        a,
        a_scale,
        topk_ids,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        beta,
        linear_beta,
        out_dtype=None,
        out=None,
    ):
        """sglang's k3_a8w4_moe(..., a_mx=(a, a_scale)), as KimiK3MoEHipMixin._run_a8w4 calls it: aiter's
        moe_sorting into block_m-row blocks, gateup, down and the fp32 top-k reduce into out."""
        num_tokens, hidden = a.shape
        num_experts, top_k, inter_dim = w1.shape[0], topk_ids.shape[1], w1.shape[1] // 2
        # KimiK3MoEHipMixin._a8w4_moe_min_tokens: the experts are built for these; elsewhere aiter's fused_moe runs
        if hidden % 512 or inter_dim not in (384, 512) or top_k != 16 or num_experts > 1024:
            raise NotImplementedError(
                "sglang's k3_a8w4_moe: a hidden size a multiple of 512, inter 384 or 512, top-16, 1024 experts at most"
            )
        # the only layout k3_a8w4_moe reads is aiter's gate-up-interleaved preshuffle, its scales 2-D; the
        # row-major variant's are 3-D
        if w1_scale.dim() != 2 or w2_scale.dim() != 2:
            raise NotImplementedError(
                "sglang's k3_a8w4_moe: gate-up-interleaved weights and their 2-D scales, not row-major ones"
            )
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe

        if out is None:
            out = torch.empty(num_tokens, w2.shape[1], dtype=torch.bfloat16, device=a.device)
        # with a_mx, hidden_states gives the shape alone; the kernels read the codes and scales as bytes, as
        # sglang's quant_mxfp8 hands them
        k3_a8w4_moe(
            a,
            topk_ids,
            topk_weights,
            w1,
            w1_scale,
            w2,
            w2_scale,
            beta=float(beta),
            linear_beta=float(linear_beta),
            out=out,
            a_mx=(a.view(torch.uint8), a_scale.view(torch.uint8)),
        )
        return {"out": out}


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
