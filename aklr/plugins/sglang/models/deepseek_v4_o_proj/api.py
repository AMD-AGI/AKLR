# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import sys
from typing import Any, NamedTuple

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v4_o_proj.contract import DEEPSEEK_V4_O_PROJ

__all__ = ["MODEL", "DeferredOProj", "deepseek_v4_o_proj", "project_wo_a"]

MODEL = "sglang.srt.models.deepseek_v4"
_FP8_HIP = "sglang.srt.layers.quantization.fp8_hip"
_VERSIONS = ("1.0.0",)
# sglang's wo_a weight block that it shuffles at load and its fused front end quantizes by (WO_A_MXFP8_BLOCK32)
_WO_A_BLOCK = 32
# from this many rows sglang's aiter route hands a GEMM to its FlyDSL kernel (fp8_hip._FLYDSL_MXFP8_MIN_M)
_FLYDSL_MIN_ROWS = 2048


@api(DEEPSEEK_V4_O_PROJ)
def deepseek_v4_o_proj(x, positions, cos, sin, w_a, w_a_scale, w_b, w_b_scale, out=None): ...


class DeferredOProj(NamedTuple):
    """The output projection the wo_a route took: the op's ``call``, and what sglang's own wo_a reads (``attn``,
    its ``o`` and ``positions``) should the op decline at wo_b. Not a tensor, so sglang's _project_wo_b hands it to
    wo_b as it is, and wo_b's fp8_hip.apply_dense to the wo_b route."""

    call: dict[str, Any]
    attn: Any
    o: Any
    positions: Any

    def sglang_wo_a(self):
        """sglang's own wo_a of this branch (its fused inverse RoPE + quant, then the batched GEMM): bf16 [rows, G, R]."""
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
            apply_wo_a_fp8_mxscale_fused_invrope,
        )

        attn = self.attn
        groups = attn.n_local_groups
        cos, sin = self.call["cos"], self.call["sin"]
        return apply_wo_a_fp8_mxscale_fused_invrope(
            self.o,
            self.positions,
            cos,
            sin,
            groups,
            attn.wo_a.weight.view(groups, attn.o_lora_rank, -1),
            attn.wo_a.weight_scale_inv.data,
        )


def _on_aiter_gemm(linear, rows: int) -> bool:
    """Whether sglang's Fp8LinearMethod.apply runs ``linear`` through fp8_hip.apply_dense on aiter's MXFP8 GEMM, with
    no bias, and not on its FlyDSL kernel at this many rows."""
    method = getattr(linear, "quant_method", None)
    backend = getattr(method, "mxfp8_dense_backend", None)
    return (
        backend is not None
        and not getattr(method, "use_marlin", False)
        and getattr(method, "block_fp8_as_mxfp8", False)
        and backend.is_gfx95()
        and backend.is_gfx95_mxfp8_aiter()
        and getattr(linear, "block_fp8_mxfp8_ready", False)
        and getattr(linear, "bias", None) is None
        and not (getattr(linear, "weight_scale_mx_flydsl", None) is not None and rows >= _FLYDSL_MIN_ROWS)
    )


def _marked(weight):
    """``weight`` as the op reads one in aiter's (16, 16) shuffle: a view marked ``is_shuffled``, which sglang's
    parameter may not carry after copy_or_rebind_param."""
    if getattr(weight, "is_shuffled", False) is True:
        return weight
    marked = weight.view(weight.shape)
    marked.is_shuffled = True
    return marked


def _e8m0(scale):
    """sglang's uint8 e8m0 exponent bytes as the op's float8_e8m0fnu, the same storage."""
    import torch

    return scale.view(torch.float8_e8m0fnu) if scale.dtype == torch.uint8 else scale


def _declines(self, o, wo_a_quant_freqs) -> bool:
    """Whether sglang takes another branch of _project_wo_a / _project_wo_b than the op's: the fused inverse RoPE +
    MXFP8 quant front end of a 32 x 32-block fp8 wo_a (gfx950), then a wo_b of the attention TP rank's own input on
    aiter's MXFP8 GEMM, which quantizes the bf16 projection itself."""
    # the decode that returned wo_a's MXFP8 operand already, the bf16 / CUDA / NPU wo_a branches: sglang binds its
    # fused front end where ROCm has aiter's inverse_rope_group_quant and mxscale BMM
    if wo_a_quant_freqs is not None or not getattr(self, "wo_a_fp8", False):
        return True
    import torch
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import is_wo_a_fp8_fused_invrope_supported
    from sglang.srt.runtime_context import get_exec, get_forward
    from sglang.srt.utils import is_hip, is_npu

    model = sys.modules[MODEL]
    if not is_hip() or is_npu() or not is_wo_a_fp8_fused_invrope_supported():
        return True
    # a subclass's own _project_wo_b (ERNIE 5.5's) reads the projection as a tensor
    if type(self) is not model.MQALayer:
        return True
    # aiter's inverse_rope_group_quant aborts the process on any other o, which sglang's own call would hit too
    if not (o.dim() == 3 and o.dtype == torch.bfloat16 and o.is_contiguous()) or o.shape[0] == 0:
        return True
    wo_a = self.wo_a
    if wo_a.weight.shape[-1] // wo_a.weight_scale_inv.shape[-1] != _WO_A_BLOCK:
        return True
    wo_b = self.wo_b
    # wo_b's RowParallelLinear: an input it splits, or the sequence-parallel reduce-scatter, takes another path
    if not _on_aiter_gemm(wo_b, o.shape[0]) or not getattr(wo_b, "input_is_parallel", False):
        return True
    if get_forward().sp_active:
        return True
    # the op sums in an order of its own
    return bool(get_exec().deterministic.enable_deterministic_inference)


def project_wo_a(self, o, *, positions, wo_a_quant_freqs):
    """What the route on MQALayer._project_wo_a (models/deepseek_v41/fp8_preshuffled) offers this op: the fused
    branch's wo_a (aiter's inverse_rope_group_quant, then the batched MXFP8 GEMM) and the wo_b that follows (sglang's
    MXFP8 quantization of the bf16 projection, then aiter's GEMM). Where the op takes the call, nothing launches here;
    the projection is handed on deferred, and wo_b's fp8_hip.apply_dense runs the op inside wo_b's forward, whose
    all-reduce stays sglang's. Every other branch, and a call the op declines, stays on sglang's code, its routes on
    the single GEMMs included."""
    if _declines(self, o, wo_a_quant_freqs):
        return FallbackReason.OUT_OF_CONTRACT
    model = sys.modules[MODEL]
    groups = self.n_local_groups
    # sglang's bf16 tables of this branch, cached across layers
    cos, sin = model._freqs_cis_to_cos_sin(self.freqs_cis, o.dtype, o.device)
    wo_b = self.wo_b
    w_b = _marked(wo_b.weight) if getattr(wo_b, "mxfp8_aiter_preshuffled", False) else wo_b.weight
    call = dict(
        x=o,
        positions=positions,
        cos=cos,
        sin=sin,
        w_a=_marked(self.wo_a.weight.view(groups, self.o_lora_rank, -1)),
        w_a_scale=_e8m0(self.wo_a.weight_scale_inv.data),
        w_b=w_b,
        w_b_scale=_e8m0(wo_b.weight_scale_mx_e8m0),
    )
    reason = deepseek_v4_o_proj.fallback_reason(**call)
    if reason is not None:
        return reason
    return DeferredOProj(call, self, o, positions)


@sglang_route(f"{_FP8_HIP}.apply_dense", versions=_VERSIONS, around=True)
def _apply_dense(orig, method, layer, x, bias):
    """wo_b's dense apply of a projection the wo_a route deferred: the op's one call, bf16 [rows, hidden], which
    wo_b's forward then all-reduces as sglang does. Should the op decline now, sglang's own wo_a, then this apply on
    its bf16 output. Any other input is sglang's, untouched."""
    if not isinstance(x, DeferredOProj):
        return orig(method, layer, x, bias)
    if layer is not x.attn.wo_b or bias is not None:
        raise RuntimeError("a deferred DeepSeek-V4 output projection reached another linear than its wo_b")
    out = deepseek_v4_o_proj(**x.call)
    if isinstance(out, FallbackReason):
        return orig(method, layer, x.sglang_wo_a().flatten(1), bias)
    return out
