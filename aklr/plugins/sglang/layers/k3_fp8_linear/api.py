# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The ops' api and their sglang routes.

sglang 0.5.23 reads Kimi-K3's dense weights in bf16 at every decode step; at the few rows of a decode or verify step
those GEMMs stream their weights, so reading fewer bytes is what is left, and past a few hundred rows the MFMA. After
the weights load (``KimiK3LinearForCausalLM.post_load_weights``) the plugin makes lower-precision copies of two of
them (``attach``):

- the KDA in-projection, merged: the [q, k, v, g] projection (``fused_qkvg_proj``) over sglang's merged [f_a | b | pad]
  weight (``_bfa_w``), the one GEMM sglang 0.5.23 merges only for a checkpoint without a quantization config; an fp8
  copy (W8A16, kimi_k3_fp8_linear) and an MXFP8 one (W8A8, kimi_k3_mxfp8_linear), which kda_in_proj's route reads
  (``in_projection``);
- the MoE layer's merged front without its router ([shared gate_up | latent down_proj] of ``_front_w``; the router
  stays bf16): an MXFP8 copy, which the ``_k3_bf16_gemm`` route reads at the rows kimi_k3_latent_moe leaves to sglang's
  own front GEMM (a concurrency-48 verify step's), through kimi_k3_mxfp8_moe_front in one launch.

The fp8 copies serve up to ``MAX_ROWS`` rows, the MXFP8 ones up to ``MX_MAX_ROWS``, sglang's bf16 GEMMs past them. A
copy is made only of a weight its layout tiles, and only where the dispatcher serves its op at some of those rows (a
measured schema of its shape), asked before anything is quantized: without the schemas the server runs as it would
without the routes, holding no copy. While ``AKLR_EXPORT`` records the calls the copies are made unasked, so that the
calls recorded are the model's own. One line is logged at load either way. ``AKLR_DISABLE=<op>@1.0`` hands every call
of that op back."""

from __future__ import annotations

import logging
import math

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.k3_fp8_linear.contract import (
    KIMI_K3_FP8_LINEAR,
    KIMI_K3_MXFP8_LINEAR,
    KIMI_K3_MXFP8_MOE_FRONT,
)

__all__ = [
    "MAX_ROWS",
    "MX_MAX_ROWS",
    "attach",
    "in_projection",
    "kimi_k3_fp8_linear",
    "kimi_k3_mxfp8_linear",
    "kimi_k3_mxfp8_moe_front",
    "quantize",
    "quantize_mx",
]

_LOGGER = logging.getLogger(__name__)
_MODULE = "sglang.srt.models.kimi_k3"
_VERSIONS = ("0.5.23",)
# the rows the fp8 (W8A16) copies serve: a decode or verify step's up to concurrency 16
MAX_ROWS = 128
# the rows the MXFP8 (W8A8) copies serve: up to a concurrency-48 verify step's, where the projections are MFMA-bound
MX_MAX_ROWS = 384
FP8_MAX = 448.0


@api(KIMI_K3_FP8_LINEAR)
def kimi_k3_fp8_linear(x, weight, weight_scale, out_dtype=None, out=None): ...


@api(KIMI_K3_MXFP8_LINEAR)
def kimi_k3_mxfp8_linear(x, weight, weight_scale, out_dtype=None, out=None): ...


@api(KIMI_K3_MXFP8_MOE_FRONT)
def kimi_k3_mxfp8_moe_front(
    x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out_dtype=None, out=None
): ...


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """weight [N, K] (bf16) as kimi_k3_fp8_linear takes it: its float8_e4m3fn codes, a row's by max |row| / 448 and
    rounded to nearest, in aiter's 16 x 16 preshuffled layout, and those float32 scales [N]."""
    from aiter.ops.shuffle import shuffle_weight

    w = weight.float()
    scale = (w.abs().amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny) / FP8_MAX).contiguous()
    codes = (w / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    del w
    return shuffle_weight(codes, layout=(16, 16)), scale


def quantize_mx(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """weight [N, K] (bf16) as kimi_k3_mxfp8_linear takes it: its MXFP8 codes (float8_e4m3fn) and e8m0 block scales in
    the scaled MFMA's tiled order, viewed [N, K] and [N, K / 32]."""
    from aklr.plugins.sglang.layers.k3_fp8_linear.reference import quantize_mxfp8

    n, k = weight.shape
    codes, scales = quantize_mxfp8(weight)
    tiled = codes.view(torch.uint8).view(n // 16, 16, k // 128, 2, 4, 16).permute(0, 2, 4, 1, 3, 5)
    tiled_scales = scales.view(n // 16, 16, k // 128, 4).permute(0, 3, 1, 2)
    return (
        tiled.reshape(n, k).view(torch.float8_e4m3fn),
        tiled_scales.reshape(n, k // 32).view(torch.float8_e8m0fnu),
    )


def _served(op, rows, weight, *operands, **params) -> FallbackReason | None:
    """None where the dispatcher serves ``op`` on these operands at some of ``rows``, else the first reason."""
    x = torch.empty(max(rows), weight.shape[1], dtype=torch.bfloat16, device=weight.device)
    reason = None
    for n in rows:
        served = op.serving(x[:n], weight, *operands, **params)
        if not isinstance(served, FallbackReason):
            return None
        reason = reason or served
    return reason


def _pooled(shapes, device) -> list[torch.Tensor]:
    """Empty tensors of ``shapes`` ((shape, dtype) each) carved from one device buffer, each 256-byte aligned. A kind's
    copies in one allocation keep them out of the caching allocator's segments the quantizing passes through: one
    copy in such a segment holds it from going back to the device while the rest of sglang's load fills its free
    part."""
    sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in shapes]
    offsets, total = [], 0
    for n in sizes:
        offsets.append(total)
        total += -(-n // 256) * 256
    buffer = torch.empty(total, dtype=torch.uint8, device=device)
    return [buffer[o : o + n].view(dtype).view(shape) for o, n, (shape, dtype) in zip(offsets, sizes, shapes)]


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


def _in_proj_parts(attn) -> tuple[torch.Tensor, torch.Tensor] | None:
    """A KDA layer's [q, k, v, g] weight and sglang's merged [f_a | b | pad] one, where its in-projection is the one
    kda_in_proj's route runs from the copies: the full-rank gate, [f_a | b] merged at load, sglang's own merged
    in-projection off, both plain bf16 weights of one width, f_a as wide as f_b's input. Else None."""
    if not getattr(attn, "use_full_rank_gate", False) or getattr(attn, "_qkvgbfa_sizes", None) is not None:
        return None
    qkvg = _plain_linear_weight(getattr(attn, "fused_qkvg_proj", None))
    bfa = getattr(attn, "_bfa_w", None)
    if (
        qkvg is None
        or not isinstance(bfa, torch.Tensor)
        or bfa.dtype != torch.bfloat16
        or bfa.dim() != 2
        or bfa.shape[1] != qkvg.shape[1]
        or attn._bfa_fa_size != attn._bfa_f_b_w.shape[1]
    ):
        return None
    return qkvg, bfa


def _in_proj_weight(attn) -> torch.Tensor:
    """The merged in-projection's bf16 weight [q, k, v, g | f_a | b | pad] (made for the quantizing pass only)."""
    return torch.cat(_in_proj_parts(attn))


def _in_proj_shape(attn) -> tuple[int, int]:
    qkvg, bfa = _in_proj_parts(attn)
    return qkvg.shape[0] + bfa.shape[0], qkvg.shape[1]


def _front_rows(moe) -> tuple[int, int, int] | None:
    """(gate_up, router, latent) rows of a MoE layer's merged bf16 front, where its MXFP8 copy can hold the gate_up
    and latent rows (whole 16-row tiles, 128-wide chunks), else None."""
    sizes = getattr(moe, "_front_sizes", None)
    w = getattr(moe, "_front_w", None)
    if not isinstance(w, torch.Tensor) or sizes is None or len(sizes) != 3 or w.dtype != torch.bfloat16:
        return None
    gate_up, _, latent = sizes
    if gate_up % 16 or latent % 16 or w.shape[1] % 128:
        return None
    return tuple(sizes)


def _front_weight(moe) -> torch.Tensor:
    gate_up, router, _ = _front_rows(moe)
    w = moe._front_w
    return torch.cat([w[:gate_up], w[gate_up + router :]])


def _front_shape(moe) -> tuple[int, int]:
    gate_up, _, latent = _front_rows(moe)
    return gate_up + latent, moe._front_w.shape[1]


def _front_parts(moe, codes, scales) -> tuple:
    """kimi_k3_mxfp8_moe_front's weights of a MoE layer: views of its MXFP8 copy's gate_up and latent rows and its bf16
    router rows."""
    gate_up, router, _ = moe._front_sizes
    return (
        codes[:gate_up],
        scales[:gate_up],
        moe._front_w[gate_up : gate_up + router],
        codes[gate_up:],
        scales[gate_up:],
    )


# a MoE layer's merged front weight, by its data pointer: (the weight, kimi_k3_mxfp8_moe_front's weights of its copy)
_FRONTS: dict[int, tuple] = {}


class _Copy:
    """A kind of copy: its precision's name, the op that reads it, the rows it serves, how a bf16 weight [N, K] is
    quantized to it (codes, scales), the scales' shape and dtype, whether its codes are marked shuffled (aiter's
    preshuffle); whether a weight of [N, K] tiles as it holds it."""

    def __init__(self, name, op, max_rows, quantize_fn, scale_shape, scale_dtype, shuffled, tiles):
        self.name, self.op, self.max_rows, self.quantize = name, op, max_rows, quantize_fn
        self.scale_shape, self.scale_dtype, self.shuffled, self.tiles = (
            scale_shape,
            scale_dtype,
            shuffled,
            tiles,
        )

    def placeholder(self, n, k, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Codes and scales of a [N, K] weight as this copy holds them, unset: what the dispatcher reads of them (their
        shapes, dtypes and layout mark) without quantizing anything."""
        codes = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=device)
        codes.is_shuffled = self.shuffled
        return codes, torch.empty(self.scale_shape(n, k), dtype=self.scale_dtype, device=device)


def _fp8_copy() -> _Copy:
    """An fp8 copy, read by kimi_k3_fp8_linear: aiter's 16 x 16 preshuffle of 16-row by 32-byte tiles."""
    return _Copy(
        "fp8",
        kimi_k3_fp8_linear,
        MAX_ROWS,
        quantize,
        lambda n, k: (n,),
        torch.float32,
        shuffled=True,
        tiles=lambda n, k: n % 16 == 0 and k % 32 == 0,
    )


def _mx_copy(op=None) -> _Copy:
    """An MXFP8 copy, read by kimi_k3_mxfp8_linear or ``op``: 16-row tiles of 128-wide chunks."""
    return _Copy(
        "MXFP8",
        op or kimi_k3_mxfp8_linear,
        MX_MAX_ROWS,
        quantize_mx,
        lambda n, k: (n, k // 32),
        torch.float8_e8m0fnu,
        shuffled=False,
        tiles=lambda n, k: n % 16 == 0 and k % 128 == 0,
    )


def _attach(kind, modules, weight_of, shape_of, attr, copy, weights_of=None) -> None:
    """``copy``'s copies (``attr``: (codes, scales)) of one kind of weight of ``modules``, where the dispatcher serves
    the copy's op on the first module's at some of its rows; existing copies refreshed in place (captured graphs hold
    their storage). ``weights_of(module, codes, scales)``: the op's weights where they are not the copy alone."""
    shapes = [shape_of(module) for module in modules]
    if not modules or not all(copy.tiles(*shape) for shape in shapes):
        return
    if getattr(modules[0], attr, None) is None and not env.AKLR_EXPORT:
        first = copy.placeholder(*shapes[0], weight_of(modules[0]).device)
        weights = weights_of(modules[0], *first) if weights_of else first
        reason = _served(copy.op, range(1, copy.max_rows + 1), *weights, out_dtype=torch.bfloat16)
        if reason is not None:
            _LOGGER.warning("aklr k3 fp8 linear: no %s copy of the %s (%s)", copy.name, kind, reason.value)
            return
    fresh = [
        (module, shape)
        for module, shape in zip(modules, shapes)
        if getattr(module, attr, None) is None or tuple(getattr(module, attr)[0].shape) != shape
    ]
    if fresh:
        specs = [
            spec
            for _, (n, k) in fresh
            for spec in (((n, k), torch.float8_e4m3fn), (copy.scale_shape(n, k), copy.scale_dtype))
        ]
        tensors = _pooled(specs, weight_of(fresh[0][0]).device)
        for i, (module, _) in enumerate(fresh):
            setattr(module, attr, (tensors[2 * i], tensors[2 * i + 1]))
    n_bytes = 0
    for module in modules:
        codes, scales = copy.quantize(weight_of(module))
        held = getattr(module, attr)
        held[0].copy_(codes)
        held[1].copy_(scales)
        # the dispatcher reads the layout off the tensor (aiter's shuffle_weight marks its output): the copy carries it
        held[0].is_shuffled = getattr(codes, "is_shuffled", False)
        n_bytes += codes.numel() + scales.numel() * scales.element_size()
    _LOGGER.warning(
        "aklr k3 fp8 linear: %s copies of %d %s weights (%.2f GB), served up to %d rows",
        copy.name,
        len(modules),
        kind,
        n_bytes / 2**30,
        copy.max_rows,
    )


def attach(model) -> None:
    """The copies of every KDA in-projection and MoE front of ``model`` (sglang's KimiK3LinearForCausalLM), each kind
    where the dispatcher serves its op on the first layer's."""
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MoE

    layers = [layer for layer in model.model.layers if hasattr(layer, "mlp")]
    attns = [
        layer.self_attn
        for layer in layers
        if isinstance(layer.self_attn, KimiK3DeltaAttention) and _in_proj_parts(layer.self_attn) is not None
    ]
    moes = [layer.mlp for layer in layers if isinstance(layer.mlp, KimiK3MoE)]
    # the fronts sglang runs as one merged GEMM (KimiK3MoE._forward_fused's)
    fronts = [moe for moe in moes if _front_rows(moe) is not None and moe._eligible_for_fused_front]
    for attr, copy in (("_aklr_fp8_in_proj", _fp8_copy()), ("_aklr_mxfp8_in_proj", _mx_copy())):
        _attach("KDA in-projection", attns, _in_proj_weight, _in_proj_shape, attr, copy)
    for attn in attns:
        sizes = [*attn.split_sizes, attn._bfa_fa_size, attn._bfa_b_size]
        attn._aklr_in_proj_sizes = [*sizes, _in_proj_shape(attn)[0] - sum(sizes)]
    _attach(
        "MoE front",
        fronts,
        _front_weight,
        _front_shape,
        "_aklr_mxfp8_front",
        _mx_copy(kimi_k3_mxfp8_moe_front),
        weights_of=_front_parts,
    )
    # sglang builds every front anew at each post-load: the registry holds this load's alone
    _FRONTS.clear()
    for moe in fronts:
        held = getattr(moe, "_aklr_mxfp8_front", None)
        if held is not None:
            _FRONTS[moe._front_w.data_ptr()] = (moe._front_w, _front_parts(moe, *held))


def in_projection(attn, hidden_states) -> torch.Tensor | None:
    """The merged KDA in-projection [q, k, v, g | f_a | b | pad] of ``hidden_states`` (bf16, as sglang's GEMMs) from
    the layer's copy that serves the rows (the fp8 one up to MAX_ROWS rows, else the MXFP8 one up to MX_MAX_ROWS), or
    None where none does."""
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if rows == 0 or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        return None
    for attr, op, max_rows in (
        ("_aklr_fp8_in_proj", kimi_k3_fp8_linear, MAX_ROWS),
        ("_aklr_mxfp8_in_proj", kimi_k3_mxfp8_linear, MX_MAX_ROWS),
    ):
        held = getattr(attn, attr, None)
        if held is not None and rows <= max_rows:
            out = op(hidden_states, *held, out_dtype=torch.bfloat16)
            if not isinstance(out, FallbackReason):
                return out
    return None


def _row_count_invariant_inference() -> bool:
    """Whether the server runs batch-invariant or deterministic inference."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    return is_batch_invariant_mode_enabled() or get_exec().deterministic.enable_deterministic_inference


@sglang_route(f"{_MODULE}.KimiK3LinearForCausalLM.post_load_weights", versions=_VERSIONS, around=True)
def _post_load_weights(orig, self):
    """sglang's post-load (its merged weights built), then the copies of three of them."""
    result = orig(self)
    attach(self)
    return result


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
@sglang_route(f"{_MODULE}._k3_bf16_gemm", versions=_VERSIONS)
def _k3_bf16_gemm(x, weight, out=None, out_dtype=None):
    """sglang's Kimi-K3 bf16 GEMM, for a MoE layer's merged front (KimiK3MoE._forward_fused's at the rows
    kimi_k3_latent_moe leaves to sglang) from the layer's MXFP8 copy where kimi_k3_mxfp8_moe_front serves the rows:
    one launch, the router's bf16 rows in it, out in sglang's dtype (bf16 on ROCm). Any other GEMM is sglang's, and
    every one under batch-invariant or deterministic inference, which a precision chosen by the row count would break."""
    held = _FRONTS.get(weight.data_ptr())
    if (
        held is None
        or _row_count_invariant_inference()
        or held[0] is not weight
        or out is not None
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or not 0 < x.shape[0] <= MX_MAX_ROWS
        or not x.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return kimi_k3_mxfp8_moe_front(x, *held[1], out_dtype=out_dtype or x.dtype)
