# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op's api and its sglang routes.

sglang 1.0.0 reads Kimi-K3's dense weights in bf16 at every decode step; at the few rows of a decode or verify step
those GEMMs stream their weights near the HBM roof already, so reading half the bytes is what is left. After the
weights load (``KimiK3LinearForCausalLM.post_load_weights``) the plugin quantizes four of them per channel to an fp8 copy
(``attach``): the merged KDA in-projection ([q, k, v, g | f_a | b | pad], ``_qkvgbfa_layer``), the MoE layer's merged
front without its router ([shared gate_up | latent down_proj] of ``_front_w``; the router stays bf16), the KDA and
MLA layers' o_proj and the MoE layer's latent up-projection (``routed_expert_up_proj``, the replicated GEMM sglang runs
past the column-parallel tail's rows). Its routes then run those projections from the copies (``KimiK3MoE._fused_front``
and the plain linear method's ``apply`` / ``apply_into`` for a layer holding a copy here, the in-projection from
kda_in_proj's route) up to ``MAX_ROWS`` rows, sglang's bf16 GEMM above. The copies are made only where the
dispatcher serves the op at some of those rows on every kind of layer (a measured schema of each shape): without
the schemas the server runs as it would without the routes, holding no copy. One line is logged at load either
way. ``AKLR_DISABLE=kimi_k3_fp8_linear@1.0`` hands every call back."""

from __future__ import annotations

import logging
import math

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.k3_fp8_linear.contract import KIMI_K3_FP8_LINEAR, KIMI_K3_FP8_MOE_FRONT

__all__ = ["MAX_ROWS", "attach", "kimi_k3_fp8_linear", "kimi_k3_fp8_moe_front", "quantize"]

_LOGGER = logging.getLogger(__name__)
_MODULE = "sglang.srt.models.kimi_k3"
_VERSIONS = ("1.0.0",)
# a decode or verify step's rows the copies serve (concurrency 1 to 16 at 8 verify tokens a request)
MAX_ROWS = 128
_PROBE_ROWS = (8, 16, 64, MAX_ROWS)
FP8_MAX = 448.0


@api(KIMI_K3_FP8_LINEAR)
def kimi_k3_fp8_linear(x, weight, weight_scale, out_dtype=None, out=None): ...


@api(KIMI_K3_FP8_MOE_FRONT)
def kimi_k3_fp8_moe_front(
    x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out=None
): ...


def quantize(weight: torch.Tensor, shuffled: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """weight [N, K] (bf16) as the ops take it: its float8_e4m3fn codes, a row's by max |row| / 448 and rounded to
    nearest, in aiter's 16 x 16 preshuffled layout (kimi_k3_fp8_linear's) or row-major (kimi_k3_fp8_moe_front's),
    and those float32 scales [N]."""
    w = weight.float()
    scale = (w.abs().amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny) / FP8_MAX).contiguous()
    codes = (w / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    del w
    if not shuffled:
        return codes, scale
    from aiter.ops.shuffle import shuffle_weight

    return shuffle_weight(codes, layout=(16, 16)), scale


def _served(op, model_dim, device, *operands, **params) -> FallbackReason | None:
    """None where the dispatcher serves ``op`` on these operands at some of the probe rows, else the first reason."""
    reason = None
    for rows in _PROBE_ROWS:
        x = torch.empty(rows, model_dim, dtype=torch.bfloat16, device=device)
        served = op.serving(x, *operands, **params)
        if not isinstance(served, FallbackReason):
            return None
        reason = reason or served
    return reason


def _front_rows(moe) -> tuple[int, int, int] | None:
    """(gate_up, router, latent) rows of a MoE layer's merged float32 front, or None where it has none."""
    sizes = getattr(moe, "_front_sizes", None)
    if getattr(moe, "_front_w", None) is None or sizes is None or len(sizes) != 3:
        return None
    if moe._front_w.dtype != torch.bfloat16 or not moe._front_fp32:
        return None
    return tuple(sizes)


def _front_weight(moe) -> torch.Tensor:
    gate_up, router, _ = _front_rows(moe)
    w = moe._front_w
    return torch.cat([w[:gate_up], w[gate_up + router :]])


def _copy_shape(module, weight_of) -> tuple[int, int]:
    """[rows, K] of the copy ``weight_of`` makes of ``module`` (a front's without materializing its [gate_up |
    latent] rows)."""
    if weight_of is _front_weight:
        gate_up, _, latent = _front_rows(module)
        return gate_up + latent, module._front_w.shape[1]
    return tuple(weight_of(module).shape)


def _pooled(specs, device) -> list[torch.Tensor]:
    """Empty tensors of ``specs`` ((shape, dtype) each) carved from one device buffer, each 256-byte aligned. A kind's
    copies in one allocation keep them out of the caching allocator's segments the quantizing passes through: one
    copy in such a segment holds it from going back to the device while the rest of sglang's load fills its free part
    (0.9 GiB a GPU of the fp8 copies, made one by one)."""
    sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in specs]
    offsets, total = [], 0
    for n in sizes:
        offsets.append(total)
        total += -(-n // 256) * 256
    buffer = torch.empty(total, dtype=torch.uint8, device=device)
    return [buffer[o : o + n].view(dtype).view(shape) for o, n, (shape, dtype) in zip(offsets, sizes, specs)]


def _front_parts(moe, codes, scale) -> tuple:
    """kimi_k3_fp8_moe_front's weights of a MoE layer: views of its row-major fp8 copy's gate_up and latent rows and
    its bf16 router rows."""
    gate_up, router, _ = moe._front_sizes
    return (
        codes[:gate_up],
        scale[:gate_up],
        moe._front_w[gate_up : gate_up + router],
        codes[gate_up:],
        scale[gate_up:],
    )


def _in_proj_weight(attn) -> torch.Tensor | None:
    layer = getattr(attn, "_qkvgbfa_layer", None)
    w = getattr(layer, "weight", None)
    return w if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.dim() == 2 else None


def _plain_linear_weight(linear) -> torch.Tensor | None:
    """A linear's weight where it is sglang's plain bf16 one without a bias, else None."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    w = getattr(linear, "weight", None)
    if (
        type(getattr(linear, "quant_method", None)) is not UnquantizedLinearMethod
        or getattr(linear, "bias", None) is not None
    ):
        return None
    return w if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.dim() == 2 else None


def attach(model) -> None:
    """The fp8 copies on every KDA in-projection, MoE front, attention o_proj and MoE latent up-projection of ``model``
    (sglang's KimiK3LinearForCausalLM), where the dispatcher serves the op on the first layer of each kind; existing
    copies are refreshed in place (captured graphs hold their storage)."""
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MLAAttention, KimiK3MoE

    layers = [layer for layer in model.model.layers if hasattr(layer, "mlp")]
    kinds = {
        "KDA in-projection": (
            [layer.self_attn for layer in layers if isinstance(layer.self_attn, KimiK3DeltaAttention)],
            _in_proj_weight,
            "_aklr_fp8_in_proj",
            torch.bfloat16,
        ),
        "MoE front": (
            [layer.mlp for layer in layers if isinstance(layer.mlp, KimiK3MoE) and _front_rows(layer.mlp)],
            _front_weight,
            "_aklr_fp8_front",
            torch.float32,
        ),
        "attention o_proj": (
            [
                layer.self_attn.o_proj
                for layer in layers
                if isinstance(layer.self_attn, (KimiK3DeltaAttention, KimiK3MLAAttention))
                and getattr(layer.self_attn, "o_proj", None) is not None
            ],
            _plain_linear_weight,
            "_aklr_fp8_linear",
            torch.bfloat16,
        ),
        "MoE latent up-projection": (
            [
                layer.mlp.routed_expert_up_proj
                for layer in layers
                if isinstance(layer.mlp, KimiK3MoE)
                and getattr(layer.mlp, "routed_expert_up_proj", None) is not None
            ],
            _plain_linear_weight,
            "_aklr_fp8_linear",
            torch.bfloat16,
        ),
    }
    for kind, (modules, weight_of, attr, out_dtype) in kinds.items():
        modules = [m for m in modules if weight_of(m) is not None]
        if not modules:
            continue
        held = getattr(modules[0], attr, None)
        if held is None:
            first = quantize(weight_of(modules[0]), shuffled=attr != "_aklr_fp8_front")
            model_dim, device = first[0].shape[1], first[0].device
            if attr == "_aklr_fp8_front":
                # the front's own op, its router rows in the same launch
                reason = _served(kimi_k3_fp8_moe_front, model_dim, device, *_front_parts(modules[0], *first))
            else:
                reason = _served(kimi_k3_fp8_linear, model_dim, device, *first, out_dtype=out_dtype)
            if reason is not None:
                _LOGGER.warning("aklr fp8 linear: no fp8 copy of the %s (%s)", kind, reason.value)
                continue
        shapes = [_copy_shape(module, weight_of) for module in modules]
        fresh = [
            (module, shape)
            for module, shape in zip(modules, shapes)
            if getattr(module, attr, None) is None or tuple(getattr(module, attr)[0].shape) != shape
        ]
        if fresh:
            device = (
                weight_of(fresh[0][0]).device if attr != "_aklr_fp8_front" else fresh[0][0]._front_w.device
            )
            specs = [
                s for _, shape in fresh for s in ((shape, torch.float8_e4m3fn), ((shape[0],), torch.float32))
            ]
            tensors = _pooled(specs, device)
            for i, (module, _) in enumerate(fresh):
                codes, scale = tensors[2 * i], tensors[2 * i + 1]
                setattr(module, attr, (codes, scale))
                if attr == "_aklr_fp8_front":
                    module._aklr_fp8_front_parts = _front_parts(module, codes, scale)
        n_bytes = 0
        for module in modules:
            codes, scale = quantize(weight_of(module), shuffled=attr != "_aklr_fp8_front")
            held = getattr(module, attr)
            held[0].copy_(codes)
            held[1].copy_(scale)
            # the dispatcher reads the layout off the tensor (aiter's shuffle_weight marks its output): the copy carries it
            held[0].is_shuffled = getattr(codes, "is_shuffled", False)
            n_bytes += codes.numel() + 4 * scale.numel()
        _LOGGER.warning(
            "aklr fp8 linear: fp8 copies of %d %s weights (%.2f GB), served up to %d rows",
            len(modules),
            kind,
            n_bytes / 2**30,
            MAX_ROWS,
        )


@sglang_route(f"{_MODULE}.KimiK3LinearForCausalLM.post_load_weights", versions=_VERSIONS, around=True)
def _post_load_weights(orig, self):
    """sglang's post-load (its merged weights built), then the fp8 copies of two of them."""
    result = orig(self)
    attach(self)
    return result


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
@sglang_route(f"{_MODULE}.KimiK3MoE._fused_front", versions=_VERSIONS)
def _fused_front(self, hidden_states, cast_routed=True):
    """_fused_front up to MAX_ROWS rows from the fp8 copy: kimi_k3_fp8_moe_front's one launch (the router's bf16 rows
    in it), split as sglang splits its merged front and handled as sglang handles it. Its fp8 rows alone through
    kimi_k3_fp8_linear and the router through sglang's bf16 GEMM would be two launches as long as sglang's one
    merged GEMM, which is tuned near the HBM roof: the front stays with sglang where the front op does not serve."""
    held = getattr(self, "_aklr_fp8_front", None)
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if (
        held is None
        or not 0 < rows <= MAX_ROWS
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    parts = getattr(self, "_aklr_fp8_front_parts", None)
    fused = FallbackReason.OUT_OF_CONTRACT if parts is None else kimi_k3_fp8_moe_front(hidden_states, *parts)
    if isinstance(fused, FallbackReason):
        return fused
    # sglang's own split of its merged front's output, and its handling of the views
    import sys

    kimi_k3 = sys.modules[_MODULE]
    gate_up, router_logits, routed_input = torch.split(fused, self._front_sizes, dim=-1)
    if rows > 1 and kimi_k3._is_hip and not kimi_k3._aiter_k3_opt:
        router_logits = router_logits.contiguous()
    if cast_routed and self._moe_front_needs_dense_bf16:
        routed_input = routed_input.to(hidden_states.dtype).contiguous()
    return gate_up, router_logits, routed_input


def in_projection(attn, hidden_states) -> torch.Tensor | None:
    """The merged KDA in-projection of ``hidden_states`` from its fp8 copy (bf16, as sglang's), or None where the
    copy does not serve these rows."""
    held = getattr(attn, "_aklr_fp8_in_proj", None)
    if held is None or not 0 < hidden_states.shape[0] <= MAX_ROWS or not hidden_states.is_contiguous():
        return None
    out = kimi_k3_fp8_linear(hidden_states, *held, out_dtype=hidden_states.dtype)
    return None if isinstance(out, FallbackReason) else out


def _linear_rows(layer, x, bias):
    """The fp8 copy of ``layer`` where it holds one that serves these rows, else None."""
    held = getattr(layer, "_aklr_fp8_linear", None)
    if (
        held is None
        or bias is not None
        or x.dim() != 2
        or not 0 < x.shape[0] <= MAX_ROWS
        or not x.is_contiguous()
    ):
        return None
    return held


_LINEAR = "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod"


@sglang_route(f"{_LINEAR}.apply", versions=_VERSIONS)
def _apply(self, layer, x, bias=None):
    """sglang's plain bf16 linear of a layer holding an fp8 copy (a K3 attention o_proj or MoE latent up-projection),
    from the copy; any other layer's is sglang's."""
    held = _linear_rows(layer, x, bias)
    if held is None:
        return FallbackReason.OUT_OF_CONTRACT
    return kimi_k3_fp8_linear(x, *held, out_dtype=x.dtype)


@sglang_route(f"{_LINEAR}.apply_into", versions=_VERSIONS)
def _apply_into(self, layer, x, output, bias=None):
    """apply into caller-owned storage (K3's fused all-reduce buffer), from the copy where ``layer`` holds one."""
    held = _linear_rows(layer, x, bias)
    if (
        held is None
        or output.dtype != x.dtype
        or not output.is_contiguous()
        or output.shape != (x.shape[0], held[0].shape[0])
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = kimi_k3_fp8_linear(x, *held, out_dtype=x.dtype, out=output)
    return out if isinstance(out, FallbackReason) else output
