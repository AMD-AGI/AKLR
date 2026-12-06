# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on gfx950 for Kimi-K3.

kimi_k3_latent_moe: on aiter, KimiK3MoE._forward_fused up to its
all-reduce, on one stream: the merged front GEMM (_k3_bf16_gemm), the shared experts'
SituAndMul and down GEMM into their slice, then TopK (aiter's biased_grouped_topk on the bf16
logits and the bias cast to bf16, as select_experts hands them) and FusedMoE on aiter's runner
(fused_moe at per_1x32, Situv2 with the gate and up rows apart, the activations in MXFP8 under
AITER_SITUV2_A8W4=1, sglang's Kimi-K3 environment).

kimi_k3_mla_vc_output_gate: rocm_absorb_v_bmm's bf16 torch.bmm into a (tokens, heads, dim)
buffer, flattened, then the o_proj wrapper's fused mla_output_gate (x * sigmoid(gate) where it
does not cover the shapes).

kimi_k3_mla_prefill_gate: forward_extend's extend_attention_fwd on a zero prefix, which casts
Q, K and V to FP8 for Kimi-K3's shapes on gfx950 (SGLANG_TRITON_FP8_PREFILL_ATTN, on by
default), then the fused output gate.

kimi_k3_moe_front_gemm: sglang 0.5.24.dev809's _k3_bf16_gemm on the fp32 MoE front: its ROCm routing
(k3_bf16_gemm_hip: aiter's FlyDSL tile where aiter's bf16 GEMM table tunes the shape, which for Kimi-K3.1's
6016 x 7168 front aiter's own table does; none at 129 to 512 rows), else torch.mm into the fp32 output it
allocates (hipBLASLt on ROCm).

kimi_k3_moe_fused_front: the two launches that serve the step on sglang 0.5.24.dev809's ROCm decode path with
AKLR on, asked of AKLR's dispatch: kimi_k3_moe_front_gemm, then kimi_k3_moe_front_shared (or
kimi_k3_moe_front_split and sglang's down projection), each sglang's own where the op declines the call.

kimi_k3_moe_fused_front_sorted: the front as AKLR's routes make it (kimi_k3_moe_fused_front, or its two
launches where that declines), then the sort of the routes aiter's fused_moe makes for its BM = 16 experts
(moe_sorting, which also zeroes the experts' output)."""

import functools
import logging

import torch

from aklr.core.contract.baseline import OpBaseline

_LOGGER = logging.getLogger(__name__)
# the block of the sort aiter's fused_moe makes for its BM = 16 experts
_AITER_SORT_BLOCK = 16
_NOTED: set = set()

__all__ = [
    "KimiK3LatentMoeBaseline",
    "KimiK3MlaPrefillGateBaseline",
    "KimiK3MlaVcOutputGateBaseline",
    "KimiK3MlaVerifyQBaseline",
    "KimiK3MoeFrontGemmBaseline",
    "KimiK3MoeFrontSplitBaseline",
    "KimiK3MoeFusedFrontBaseline",
    "KimiK3MoeFusedFrontSortedBaseline",
]


def _note_once(line: str) -> None:
    """A baseline's note of which launches it ran, logged once per process."""
    if line not in _NOTED:
        _NOTED.add(line)
        _LOGGER.warning("%s", line)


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
    fused_moe into ``out``, at sglang's sorting dispatch policy."""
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
            gate_mode=GateMode.SEPARATED.value,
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
        """_forward_fused's single-collective branch (no alt stream, k3_ar_fusion off) before its
        all-reduce: _k3_bf16_gemm, then _forward_shared, then _forward_routed."""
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
        z = z.contiguous()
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
        if not kimi_k3._is_hip or kimi_k3.k3_bf16_gemm_hip(x, weight, out) is None:
            torch.mm(x, weight.t(), out=out, out_dtype=out.dtype)
        return {"out": out}


class KimiK3MoeFrontSplitBaseline(OpBaseline):
    def baseline(
        self,
        *,
        front,
        correction_bias,
        shared_act,
        routed_input,
        topk_weights,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
    ):
        """What sglang 0.5.24's _forward_fused_hip runs on its fp32 front output in decode: situ_and_mul
        on the gate and up columns with the latent's bf16 cast riding it (_forward_shared_casting_routed),
        then route_radix4's kernel on the router columns (biased_grouped_topk_gpu), here writing the
        caller's outputs."""
        from sglang.kernels.ops.activation import situ_and_mul
        from sglang.kernels.ops.moe import moe_route_radix4

        si, latent_dim = shared_act.shape[-1], routed_input.shape[-1]
        n_routed = correction_bias.shape[0]
        gate_up, logits, latent = front.split((2 * si, n_routed, latent_dim), dim=-1)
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
        return {
            "shared_act": shared_act,
            "routed_input": routed_input,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
        }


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
        """kimi_k3_moe_front_split's baseline, then the shared experts' down projection as sglang 0.5.24's
        _forward_shared_casting_routed runs it: _k3_bf16_gemm of the SiTU product into the caller's output."""
        from sglang.srt.models import kimi_k3

        split = KimiK3MoeFrontSplitBaseline().baseline(
            front=front,
            correction_bias=correction_bias,
            shared_act=shared_w2.new_empty((front.shape[0], shared_w2.shape[1])),
            routed_input=routed_input,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            renormalize=renormalize,
            beta=beta,
            linear_beta=linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )
        down = kimi_k3._k3_bf16_gemm(split.pop("shared_act"), shared_w2, out=shared_out)
        return {"shared_out": down if shared_out is None else shared_out, **split}


class KimiK3MoeFusedFrontBaseline(OpBaseline):
    def setup(self) -> None:
        """AKLR's dispatch, started as the sglang plugin starts it in the engine's process: the step's two launches
        are AKLR's ops where their measured kernels serve the call, and sglang's own where an op declines."""
        from aklr.core.runtime.dispatch import DispatcherRegistry

        DispatcherRegistry.default().init_once()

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
        """The two launches that serve the step on sglang 0.5.24's ROCm decode path with AKLR on, as its routes
        make them: the fp32 front GEMM (_k3_bf16_gemm of the merged front weight: kimi_k3_moe_front_gemm where it
        serves the call, else sglang's own tile), then the SiTU launch on that front (kimi_k3_moe_front_shared;
        where it declines kimi_k3_moe_front_split and sglang's down projection; where that declines too sglang's
        own launches). Which of them a row count gets is logged once."""
        from sglang.srt.models import kimi_k3

        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.sglang.models.kimi_k3 import api

        rows = x.shape[0]
        if shared_out is None:
            shared_out = x.new_empty((rows, shared_w2.shape[0]))
        front = api.kimi_k3_moe_front_gemm(x=x, weight=front_weight, out_dtype=torch.float32)
        gemm = "kimi_k3_moe_front_gemm"
        if isinstance(front, FallbackReason):
            gemm = f"sglang's (kimi_k3_moe_front_gemm: {front.value})"
            front = KimiK3MoeFrontGemmBaseline().baseline(x=x, weight=front_weight)["out"]
        call = {
            "front": front,
            "correction_bias": correction_bias,
            "routed_input": routed_input,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "renormalize": renormalize,
            "beta": beta,
            "linear_beta": linear_beta,
            "routed_scaling_factor": routed_scaling_factor,
        }
        outputs = {"routed_input": routed_input, "topk_weights": topk_weights, "topk_ids": topk_ids}
        situ = "kimi_k3_moe_front_shared"
        out = api.kimi_k3_moe_front_shared(shared_w2=shared_w2, shared_out=shared_out, **call)
        if isinstance(out, FallbackReason):
            declined = f"kimi_k3_moe_front_shared: {out.value}"
            out = api.kimi_k3_moe_front_split(shared_act=x.new_empty((rows, shared_w2.shape[1])), **call)
            if isinstance(out, FallbackReason):
                situ = f"sglang's ({declined}; kimi_k3_moe_front_split: {out.value})"
                outputs = KimiK3MoeFrontSharedBaseline().baseline(
                    shared_w2=shared_w2, shared_out=shared_out, **call
                )
                shared_out = outputs.pop("shared_out")
            else:
                situ = f"kimi_k3_moe_front_split and sglang's down projection ({declined})"
                kimi_k3._k3_bf16_gemm(out[0], shared_w2, out=shared_out)
        _note_once(
            f"kimi_k3_moe_fused_front's baseline at {rows} rows: the front GEMM is {gemm}, the SiTU launch {situ}"
        )
        return {"shared_out": shared_out, **outputs}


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
        """The launches that serve the step on sglang 0.5.24's ROCm decode path with AKLR on, where aiter's BM =
        16 kernels run the experts: the front as AKLR's routes make it (kimi_k3_moe_fused_front where it serves
        the call, else KimiK3MoeFusedFrontBaseline's two launches), then the sort aiter's fused_moe makes of that
        routing before its first stage, by fused_moe's own call (moe_sorting with the aux arrays, accumulating
        into the output it is handed: one launch below 75 rows, two from 75, which also zero that output). Which
        front a row count gets is noted once."""
        from aiter import fused_moe

        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.sglang.models.kimi_k3 import api

        rows = x.shape[0]
        if shared_out is None:
            shared_out = x.new_empty((rows, shared_w2.shape[0]))
        call = {
            "x": x,
            "front_weight": front_weight,
            "correction_bias": correction_bias,
            "shared_w2": shared_w2,
            "routed_input": routed_input,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "renormalize": renormalize,
            "beta": beta,
            "linear_beta": linear_beta,
            "routed_scaling_factor": routed_scaling_factor,
        }
        front = "kimi_k3_moe_fused_front"
        outputs = {"routed_input": routed_input, "topk_weights": topk_weights, "topk_ids": topk_ids}
        out = api.kimi_k3_moe_fused_front(**call, shared_out=shared_out)
        if isinstance(out, FallbackReason):
            front = f"its two launches (kimi_k3_moe_fused_front: {out.value})"
            outputs = super().baseline(**call, shared_out=shared_out)
            shared_out = outputs.pop("shared_out")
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
        _note_once(
            f"kimi_k3_moe_fused_front_sorted's baseline at {rows} rows: the front is {front}, the sort aiter's "
            "moe_sorting"
        )
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf, m_indices, reverse_sorted = (
            sort[:7]
        )
        return {
            "shared_out": shared_out,
            **outputs,
            "moe_out": moe_buf,
            "sorted_token_ids": sorted_ids,
            "sorted_weights": sorted_weights,
            "sorted_expert_ids": sorted_expert_ids,
            "num_valid_ids": num_valid_ids,
            "m_indices": m_indices,
            "reverse_sorted": reverse_sorted,
        }
