# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op's api and its sglang routes.

sglang 1.0.0 reads Kimi-K3's dense weights in bf16 at every decode step; at the few rows of a decode or verify step
those GEMMs stream their weights near the HBM roof already, so reading half the bytes is what is left. After the
weights load (``KimiK3LinearForCausalLM.post_load_weights``) the plugin quantizes three of them per channel to an fp8
copy (``attach``): the merged KDA in-projection ([q, k, v, g | f_a | b | pad], ``_qkvgbfa_layer``), the MoE layer's
merged front without its router ([shared gate_up | latent down_proj] of ``_front_w``; the router stays bf16) and the
MoE layer's latent up-projection (``routed_expert_up_proj``, the replicated GEMM sglang runs past the column-parallel
tail's rows). Its routes then run those projections from the copies (``KimiK3MoE._fused_front`` and the plain linear
method's ``apply`` / ``apply_into`` for a layer holding a copy here) up to ``MAX_ROWS`` rows, sglang's bf16 GEMM above.
The in-projection reads its copy through kda_in_proj's route, in a target verify step whose gated verify takes f_a
(every decode step of a speculative recipe); sglang's other in-projection branches keep its bf16 GEMM. The attention
o_proj has no copy: at TP8 its input is 1536 wide, a shape the ops have no schema of. The copies are made only where the
dispatcher serves the op at some of those rows on every kind of layer (a measured schema of each shape): without
the schemas the server runs as it would without the routes, holding no copy. One line is logged at load either
way. ``AKLR_DISABLE`` with a contract's id turns that op off and makes none of its copies:
``kimi_k3_fp8_linear@1.0,kimi_k3_fp8_moe_front@1.0,kimi_k3_mxfp8_linear@1.0,kimi_k3_mxfp8_moe_front@1.0`` turns off
every op here.

Past those rows, up to a concurrency-48 verify step's (``MX_MAX_ROWS``), the projections are MFMA-bound: there the
merged in-projection and the MoE front read MXFP8 copies (W8A8, x quantized every call; the router stays bf16) through
kimi_k3_mxfp8_linear and kimi_k3_mxfp8_moe_front, made the same way where those ops serve. Past its own token limit
(256) sglang splits the in-projection into two GEMMs; kda_in_proj's route runs it merged from the MXFP8 copy there
(``mx_in_projection``)."""

from __future__ import annotations

import logging
import math

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.k3_fp8_linear.contract import (
    KIMI_K3_FP8_LINEAR,
    KIMI_K3_FP8_MOE_FRONT,
    KIMI_K3_MXFP8_LINEAR,
    KIMI_K3_MXFP8_MOE_FRONT,
)

__all__ = [
    "MAX_ROWS",
    "MX_MAX_ROWS",
    "attach",
    "exact_inference",
    "kimi_k3_fp8_linear",
    "kimi_k3_fp8_moe_front",
    "kimi_k3_mxfp8_linear",
    "kimi_k3_mxfp8_moe_front",
    "mx_in_projection",
    "quantize",
    "quantize_mx",
]

_LOGGER = logging.getLogger(__name__)
_MODULE = "sglang.srt.models.kimi_k3"
_VERSIONS = ("1.0.0",)
# a decode or verify step's rows the copies serve (concurrency 1 to 16 at 8 verify tokens a request)
MAX_ROWS = 128
# the rows the MXFP8 (W8A8) copies serve: up to a concurrency-48 verify step's, where the projections are MFMA-bound
MX_MAX_ROWS = 384
FP8_MAX = 448.0
_ONLINE_UPDATE_ERROR = (
    "Online weight updates are not supported while AKLR holds fp8 or MXFP8 copies of the Kimi-K3 projections: "
    "captured CUDA graphs hold the copies, and a direct or custom-loader update skips the post-load that refreshes "
    "them. Restart with AKLR_DISABLE=kimi_k3_fp8_linear@1.0,kimi_k3_fp8_moe_front@1.0,kimi_k3_mxfp8_linear@1.0,"
    "kimi_k3_mxfp8_moe_front@1.0 to update weights online."
)


@api(KIMI_K3_FP8_LINEAR)
def kimi_k3_fp8_linear(x, weight, weight_scale, out_dtype=None, out=None): ...


@api(KIMI_K3_MXFP8_LINEAR)
def kimi_k3_mxfp8_linear(x, weight, weight_scale, out_dtype=None, out=None): ...


@api(KIMI_K3_FP8_MOE_FRONT)
def kimi_k3_fp8_moe_front(
    x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out=None
): ...


@api(KIMI_K3_MXFP8_MOE_FRONT)
def kimi_k3_mxfp8_moe_front(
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


def exact_inference() -> bool:
    """Whether the server runs batch-invariant or deterministic inference: the copies' formats (fp8 up to MAX_ROWS,
    MXFP8 up to MX_MAX_ROWS, bf16 past them) and the ops' K splits follow the row count, which such a server's results
    must not, so every route here hands its calls back."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    return is_batch_invariant_mode_enabled() or get_exec().deterministic.enable_deterministic_inference


def _aiter_installed() -> bool:
    """Whether aiter's shuffle, which the linear copies' layout is, imports: off ROCm a server has no AITER."""
    try:
        from aiter.ops.shuffle import shuffle_weight  # noqa: F401
    except ImportError:
        return False
    return True


def _disabled(contract) -> bool:
    """Whether AKLR_DISABLE turns ``contract``'s op off (AKLR as a whole, or its id): its copy is not quantized even
    to probe the dispatcher."""
    return env.all_disabled() or contract.contract_id in env.disabled_contracts()


def _may_copy() -> bool:
    """Whether any of the four ops has schemas this device serves from and is not turned off: a rank holds copies
    only then, and the verdict is alike on every rank, pipeline stages without the layers of a kind included."""
    registry = DispatcherRegistry.default()
    return any(
        registry.dispatcher(contract).table is not None
        for contract in (
            KIMI_K3_FP8_LINEAR,
            KIMI_K3_FP8_MOE_FRONT,
            KIMI_K3_MXFP8_LINEAR,
            KIMI_K3_MXFP8_MOE_FRONT,
        )
    )


def _served(op, model_dim, device, *operands, max_rows=MAX_ROWS, **params) -> FallbackReason | None:
    """None where the dispatcher serves ``op`` on these operands at some row count up to ``max_rows`` (it matches a
    workload's rows exactly), else the first reason."""
    x = torch.empty(max_rows, model_dim, dtype=torch.bfloat16, device=device)
    reason = None
    for rows in range(1, max_rows + 1):
        served = op.serving(x[:rows], *operands, **params)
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
    (2.7 GiB a GPU of the MoE fronts' MXFP8 copies, made one by one)."""
    sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in specs]
    offsets, total = [], 0
    for n in sizes:
        offsets.append(total)
        total += -(-n // 256) * 256
    buffer = torch.empty(total, dtype=torch.uint8, device=device)
    return [buffer[o : o + n].view(dtype).view(shape) for o, n, (shape, dtype) in zip(offsets, sizes, specs)]


def _front_parts(moe, codes, scale) -> tuple:
    """kimi_k3_fp8_moe_front's weights of a MoE layer (kimi_k3_mxfp8_moe_front's of its MXFP8 copy): views of the
    copy's gate_up and latent rows and its bf16 router rows."""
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
    """The fp8 copies on every KDA in-projection, MoE front and MoE latent up-projection of ``model`` (sglang's
    KimiK3LinearForCausalLM), where the dispatcher serves the op on the first layer of each kind; existing copies are
    refreshed in place (captured graphs hold their storage). sglang's direct and custom-loader weight updates skip
    the post-load that refreshes them: a model whose ops may hold a copy rejects every online update, as sglang's own
    derived weight caches do (``_derived_weight_cache_error``), on every rank alike (``_may_copy``), whichever layers
    a rank holds. An op AKLR_DISABLE turns off makes no copy."""
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MoE

    if not _aiter_installed():
        _LOGGER.warning("aklr fp8 linear: no fp8 copies (AITER is not installed)")
        return
    if exact_inference():
        _LOGGER.warning("aklr fp8 linear: no fp8 copies (batch-invariant or deterministic inference)")
        return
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
        shuffled = attr != "_aklr_fp8_front"
        modules = [
            m for m in modules if weight_of(m) is not None and (not shuffled or _shuffle_tiles(weight_of(m)))
        ]
        if not modules:
            continue
        held = getattr(modules[0], attr, None)
        if held is None:
            contract = KIMI_K3_FP8_MOE_FRONT if attr == "_aklr_fp8_front" else KIMI_K3_FP8_LINEAR
            if _disabled(contract):
                _LOGGER.warning("aklr fp8 linear: no fp8 copy of the %s (disabled)", kind)
                continue
            first = quantize(weight_of(modules[0]), shuffled=shuffled)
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
            codes, scale = quantize(weight_of(module), shuffled=shuffled)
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
    # sglang makes the in-projection's stand-in layer anew at every post-load, the merged weight in the same storage:
    # its MXFP8 copy lives on the attention module, whose storage captured graphs hold, and goes to the new stand-in
    # before the refresh
    kda = [
        layer.self_attn
        for layer in layers
        if isinstance(layer.self_attn, KimiK3DeltaAttention) and _mx_tiles(_in_proj_weight(layer.self_attn))
    ]
    for attn in kda:
        held = getattr(attn, "_aklr_mxfp8_in_proj", None)
        if held is not None and getattr(attn._qkvgbfa_layer, "_aklr_mxfp8_linear", None) is None:
            attn._qkvgbfa_layer._aklr_mxfp8_linear = held
    _attach_mx("KDA in-projection", [attn._qkvgbfa_layer for attn in kda])
    for attn in kda:
        held = getattr(attn._qkvgbfa_layer, "_aklr_mxfp8_linear", None)
        if held is not None:
            attn._aklr_mxfp8_in_proj = held
    _attach_mx_front(
        [
            layer.mlp
            for layer in layers
            if isinstance(layer.mlp, KimiK3MoE)
            and _front_rows(layer.mlp)
            and _mx_tiles(_front_weight(layer.mlp))
            and _front_rows(layer.mlp)[0] % 16 == 0
        ]
    )
    if _may_copy():
        model._derived_weight_cache_error = _ONLINE_UPDATE_ERROR


def _shuffle_tiles(weight) -> bool:
    """Whether ``weight``'s fp8 codes tile as aiter's 16 x 16 shuffle takes them (16-row tiles of 32 columns)."""
    return weight.shape[0] % 16 == 0 and weight.shape[1] % 32 == 0


def _mx_tiles(weight) -> bool:
    """Whether ``weight`` tiles as kimi_k3_mxfp8_linear holds it (16-row tiles of 128-wide chunks)."""
    return weight is not None and weight.shape[0] % 16 == 0 and weight.shape[1] % 128 == 0


def _attach_mx(kind, linears) -> None:
    """The MXFP8 copies (``_aklr_mxfp8_linear``) of the plain bf16 linears ``linears`` of one kind, where the dispatcher
    serves kimi_k3_mxfp8_linear on the first; existing copies refreshed in place."""
    if not linears:
        return
    if getattr(linears[0], "_aklr_mxfp8_linear", None) is None:
        if _disabled(KIMI_K3_MXFP8_LINEAR):
            _LOGGER.warning("aklr fp8 linear: no MXFP8 copy of the %s (disabled)", kind)
            return
        first = quantize_mx(linears[0].weight)
        reason = _served(
            kimi_k3_mxfp8_linear,
            first[0].shape[1],
            first[0].device,
            *first,
            max_rows=MX_MAX_ROWS,
            out_dtype=torch.bfloat16,
        )
        if reason is not None:
            _LOGGER.warning("aklr fp8 linear: no MXFP8 copy of the %s (%s)", kind, reason.value)
            return
    fresh = [
        linear
        for linear in linears
        if getattr(linear, "_aklr_mxfp8_linear", None) is None
        or linear._aklr_mxfp8_linear[0].shape != linear.weight.shape
    ]
    if fresh:
        specs = [
            s
            for linear in fresh
            for s in (
                (tuple(linear.weight.shape), torch.float8_e4m3fn),
                ((linear.weight.shape[0], linear.weight.shape[1] // 32), torch.float8_e8m0fnu),
            )
        ]
        tensors = _pooled(specs, fresh[0].weight.device)
        for i, linear in enumerate(fresh):
            linear._aklr_mxfp8_linear = (tensors[2 * i], tensors[2 * i + 1])
    n_bytes = 0
    for linear in linears:
        codes, scales = quantize_mx(linear.weight)
        held = linear._aklr_mxfp8_linear
        held[0].copy_(codes)
        held[1].copy_(scales)
        n_bytes += codes.numel() + scales.numel()
    _LOGGER.warning(
        "aklr fp8 linear: MXFP8 copies of %d %s weights (%.2f GB), served up to %d rows",
        len(linears),
        kind,
        n_bytes / 2**30,
        MX_MAX_ROWS,
    )


def _attach_mx_front(moes) -> None:
    """The MXFP8 copies (``_aklr_mxfp8_front``) of the MoE layers' merged fronts without their routers ([gate_up |
    latent], the gate_up rows whole 16-row tiles so each block is a view), where the dispatcher serves
    kimi_k3_mxfp8_moe_front on the first; existing copies refreshed in place."""
    if not moes:
        return
    if getattr(moes[0], "_aklr_mxfp8_front", None) is None:
        if _disabled(KIMI_K3_MXFP8_MOE_FRONT):
            _LOGGER.warning("aklr fp8 linear: no MXFP8 copy of the MoE front (disabled)")
            return
        first = quantize_mx(_front_weight(moes[0]))
        reason = _served(
            kimi_k3_mxfp8_moe_front,
            first[0].shape[1],
            first[0].device,
            *_front_parts(moes[0], *first),
            max_rows=MX_MAX_ROWS,
        )
        if reason is not None:
            _LOGGER.warning("aklr fp8 linear: no MXFP8 copy of the MoE front (%s)", reason.value)
            return
    shapes = [_copy_shape(moe, _front_weight) for moe in moes]
    fresh = [
        (moe, shape)
        for moe, shape in zip(moes, shapes)
        if getattr(moe, "_aklr_mxfp8_front", None) is None or tuple(moe._aklr_mxfp8_front[0].shape) != shape
    ]
    if fresh:
        specs = [
            s
            for _, shape in fresh
            for s in ((shape, torch.float8_e4m3fn), ((shape[0], shape[1] // 32), torch.float8_e8m0fnu))
        ]
        tensors = _pooled(specs, fresh[0][0]._front_w.device)
        for i, (moe, _) in enumerate(fresh):
            moe._aklr_mxfp8_front = (tensors[2 * i], tensors[2 * i + 1])
            moe._aklr_mxfp8_front_parts = _front_parts(moe, *moe._aklr_mxfp8_front)
    n_bytes = 0
    for moe in moes:
        codes, scales = quantize_mx(_front_weight(moe))
        held = moe._aklr_mxfp8_front
        held[0].copy_(codes)
        held[1].copy_(scales)
        n_bytes += codes.numel() + scales.numel()
    _LOGGER.warning(
        "aklr fp8 linear: MXFP8 copies of %d MoE front weights (%.2f GB), served up to %d rows",
        len(moes),
        n_bytes / 2**30,
        MX_MAX_ROWS,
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
    """_fused_front from a copy that serves the rows (the MXFP8 one up to MX_MAX_ROWS rows first, then the fp8 one up
    to MAX_ROWS): its front op's one launch (the router's bf16 rows in it), split as sglang splits its merged front
    and handled as sglang handles it. The copy's rows alone through a linear op and the router through sglang's bf16
    GEMM would be two launches as long as sglang's one merged GEMM: the front stays with sglang where no front op
    serves."""
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if (
        rows == 0
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or exact_inference()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    fused = FallbackReason.OUT_OF_CONTRACT
    parts = getattr(self, "_aklr_mxfp8_front_parts", None)
    if parts is not None and rows <= MX_MAX_ROWS:
        fused = kimi_k3_mxfp8_moe_front(hidden_states, *parts)
    if isinstance(fused, FallbackReason):
        parts = getattr(self, "_aklr_fp8_front_parts", None)
        if getattr(self, "_aklr_fp8_front", None) is None or parts is None or rows > MAX_ROWS:
            return FallbackReason.OUT_OF_CONTRACT
        fused = kimi_k3_fp8_moe_front(hidden_states, *parts)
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


def mx_in_projection(attn, hidden_states) -> torch.Tensor | None:
    """The merged KDA in-projection of ``hidden_states`` from its MXFP8 copy (bf16, as sglang's), or None where the
    copy does not serve these rows."""
    layer = getattr(attn, "_qkvgbfa_layer", None)
    held = None if layer is None else _mx_rows(layer, hidden_states, None)
    if held is None:
        return None
    out = kimi_k3_mxfp8_linear(hidden_states, *held, out_dtype=hidden_states.dtype)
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


def _mx_rows(layer, x, bias):
    """The MXFP8 copy of ``layer`` where it holds one that serves these rows, else None."""
    held = getattr(layer, "_aklr_mxfp8_linear", None)
    if (
        held is None
        or bias is not None
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or not 0 < x.shape[0] <= MX_MAX_ROWS
        or not x.is_contiguous()
    ):
        return None
    return held


_LINEAR = "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod"


@sglang_route(f"{_LINEAR}.apply", versions=_VERSIONS)
def _apply(self, layer, x, bias=None):
    """sglang's plain bf16 linear of a layer holding an fp8 copy (a K3 MoE latent up-projection) or an MXFP8 copy (the
    merged KDA in-projection), from the copy that serves the rows (MXFP8 first); any other layer's
    is sglang's."""
    if exact_inference():
        return FallbackReason.OUT_OF_CONTRACT
    held = _mx_rows(layer, x, bias)
    if held is not None:
        out = kimi_k3_mxfp8_linear(x, *held, out_dtype=x.dtype)
        if not isinstance(out, FallbackReason):
            return out
    held = _linear_rows(layer, x, bias)
    if held is None:
        return FallbackReason.OUT_OF_CONTRACT
    return kimi_k3_fp8_linear(x, *held, out_dtype=x.dtype)


@sglang_route(f"{_LINEAR}.apply_into", versions=_VERSIONS)
def _apply_into(self, layer, x, output, bias=None):
    """apply into caller-owned storage (K3's fused all-reduce buffer), from the copy where ``layer`` holds one."""
    if exact_inference():
        return FallbackReason.OUT_OF_CONTRACT
    mx = _mx_rows(layer, x, bias)
    if (
        mx is not None
        and output.dtype == x.dtype
        and output.is_contiguous()
        and output.shape == (x.shape[0], mx[0].shape[0])
    ):
        out = kimi_k3_mxfp8_linear(x, *mx, out_dtype=x.dtype, out=output)
        if not isinstance(out, FallbackReason):
            return output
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
