# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs for a Kimi-K3 MLA layer's front in a verify step under DCP8 on ROCm: its attention-residual
kernel (``attn_res``, kimi_k3_attn_res's baseline launcher), fused_qkv_a as one GEMM over the query, KV, rope and gate
rows, the q_a and kv_a norms as AITER's fused_qk_rmsnorm, q_b, the absorb's bmm by W_UK_T, the static fp8 quant
(clamped to +-448), the DCP all-gather of every rank's heads over the group and the tile of the 96 heads to the verify
kernel's.

The two GEMMs are aiter's 16-bit GEMM, as served: vLLM's ``rocm_unquantized_gemm`` hands a step's rows to its skinny
kernels (``wvSplitK`` up to 5 rows, ``wvSplitKrc`` from 10), whose calls AKLR's routes give to aiter's GEMM
(``plugins/vllm/layers/utils``), and aiter asks its providers at each call. A served process has AKLR among them (the
vLLM plugin enables it under AKLR_AITER_PLUGIN=1, as the recipes set it); ``setup`` enables it for this process the
same way, as kimi_k3_latent_moe_front's baseline does. Rows on the CPU run torch's GEMM, for the CPU tests only."""

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["KimiK3MlaFrontBaseline"]

FP8_MAX = 448.0
# fused_qkv_a's one weight [query | KV | rope | gate rows], as vLLM holds it: made at a bound call's first call, which
# is not timed, and kept for that call's two weights alone (held with it, so no other tensor takes their addresses
# while it is kept), until another call's
_FUSED: list = []
_SOURCE = "kimi_k3_mla_front's baseline: AKLR as in a served process"


def _gemm(x, weight):
    """x weight^T as the served step runs it: aiter's GEMM on the GPU."""
    if x.device.type != "cuda":
        return torch.nn.functional.linear(x, weight)
    from aiter.tuned_gemm import gemm_a16w16

    return gemm_a16w16(x, weight, None)


def _fused_weight(qkv_a_weight, g_weight):
    versions = (qkv_a_weight._version, g_weight._version)
    if not (_FUSED and _FUSED[0] is qkv_a_weight and _FUSED[1] is g_weight and _FUSED[2] == versions):
        _FUSED[:] = [qkv_a_weight, g_weight, versions, torch.cat([qkv_a_weight, g_weight])]
    return _FUSED[3]


def _fused_qk_rmsnorm(q, q_weight, k, k_weight, eps):
    """The q_a and kv_a norms in one AITER launch, as vLLM's ROCm MLA wrapper runs them."""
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


class KimiK3MlaFrontBaseline(DistOpBaseline):
    enabled_here = False

    def setup(self) -> None:
        """AKLR among the providers aiter asks, as a served process has it; left as it is where it already is."""
        try:
            from aiter import plugin
        except ImportError:
            return  # an aiter without the plugin interface runs its own kernels, served or not
        from aklr.plugins.aiter.provider import NAME, enable

        if NAME not in plugin.status()["enabled"]:
            self.enabled_here = enable(_SOURCE)

    def teardown(self) -> None:
        if self.enabled_here:
            from aiter import plugin

            from aklr.plugins.aiter.provider import NAME

            others = [name for name in plugin.status()["enabled"] if name != NAME]
            plugin.configure(source=_SOURCE, enable=others)
            self.enabled_here = False

    def baseline(
        self,
        *,
        prefix,
        delta,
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
        tp_size=8,
        eps=1e-5,
        q_packed=None,
        k_nope=None,
        k_pe=None,
        gate=None,
    ):
        """vLLM's ops; the prefix (with the delta) and a starting block's bank row written in place."""
        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

        rows = prefix.shape[0]
        heads, kv_lora, nope = kc_weight.shape
        q_lora = q_a_norm_weight.shape[0]
        lat = qkv_a_weight.shape[0]
        x = attn_res(
            prefix,
            delta,
            bank,
            res_norm_weight,
            res_proj_weight,
            in_norm_weight,
            n_blocks,
            n_blocks if write_bank else -1,
            eps,
            eps,
        )
        projected = _gemm(x, _fused_weight(qkv_a_weight, g_weight))
        latent, gate_out = projected[:, :lat], projected[:, lat:]
        q_lat, kv_normed = _fused_qk_rmsnorm(
            latent[:, :q_lora], q_a_norm_weight, latent[:, q_lora : q_lora + kv_lora], kv_a_norm_weight, eps
        )
        q = _gemm(q_lat, q_b_weight).view(rows, heads, -1)
        q_nope, q_pe = q[..., :nope], q[..., nope:]
        # W_UK_T [heads, nope, kv_lora]
        absorbed = torch.bmm(q_nope.transpose(0, 1), kc_weight.transpose(1, 2)).transpose(0, 1)
        mine = torch.cat([absorbed, q_pe], dim=-1).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        if tp_size > 1:
            group = torch.empty((tp_size, *mine.shape), dtype=mine.dtype, device=mine.device)
            dist.all_gather_into_tensor(group.view(torch.uint8), mine.contiguous().view(torch.uint8))
            every = group.permute(1, 0, 2, 3).reshape(rows, tp_size * heads, -1)
        else:
            every = mine
        kernel_heads = q_packed.shape[1]
        reps = -(-kernel_heads // every.shape[1])
        # the k rope rows and the gate as vLLM hands them on: views of the projection (its cache write and its gate
        # read them strided)
        return {
            "q_packed": every.repeat(1, reps, 1)[:, :kernel_heads].contiguous(),
            "k_nope": kv_normed,
            "k_pe": latent[:, q_lora + kv_lora :],
            "gate": gate_out,
        }
