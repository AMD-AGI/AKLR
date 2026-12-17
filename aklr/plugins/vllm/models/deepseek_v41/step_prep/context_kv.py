# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's context step (``DFlashSpeculator._prepare_graph_forward``, recorded in the draft's FULL CUDA
graph) with fewer of vLLM's kernels, each output byte vLLM's.

``precompute_and_store_context_kv`` (``DSparkDeepseekV4Model``): vLLM projects the target's combined hidden states
``main_x`` with each draft layer's ``fused_wqa_wkv``, and each of those quantizes the same bf16 rows to MXFP8 with
``mxfp8_e4m3_quantize`` before its GEMM (``RocmDotScaledMxfp8LinearKernel`` on the checkpoint's 32x32 block scales
with AITER's preshuffled weight: ``rocm_mxfp8_block32_gemm_quant``, the quantization then AITER's GEMM). The route
quantizes them once with that call and hands the layers a ``QuantizedActivation`` of it, which the kernel hands the
same GEMM as is (vLLM's ``rocm.py`` hands ``fused_wqa_wkv`` one the same way). Each layer's normed context K/V then
goes into its cache through vLLM's own call (``_insert_context_kv``: the query-and-KV
``fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`` of a query it discards) on a query left unfilled, where vLLM
zero-fills it first: the insert's K/V half never reads the query, so the cache bytes are the same. (vLLM's KV-only
``fused_deepseek_v4_kv_rope_insert``, which ``forward_kv`` calls "bit for bit" the same, is not: its RoPE half rounds
an element to a bf16 one ulp apart now and then.)

``combine_hidden_states`` (``DSparkDeepseekV4ForCausalLM``), of the graph's staged rows: vLLM normalizes the projected
rows (``main_norm``, AITER's ``rmsnorm``) into a new tensor that the caller copies into the speculator's
``hidden_states``. The route has AITER's kernel write those rows itself and returns them, and the caller's copy is of
the rows onto themselves, which PyTorch does without a launch.

Where vLLM's code runs instead:

- a cache that is not the fp8_ds_mla bytes (uint8), and ``context_slot_mappings`` that is no list of the layers';
- one quantization, for a model with a layer whose linear does not quantize the rows and then run AITER's GEMM as
  above (``takes_rocm_mxfp8_input``, and the block scales with a preshuffled weight: the Triton GEMM quantizes inside
  the kernel at decode row counts, one launch already), and for every layer of a model where the GEMMs of a
  ``QuantizedActivation`` differed from the GEMMs of the rows at the model's first call outside a capture (random
  rows, ``checks.verdict``);
- the norm, for rows not the speculator's staging (the eager rows of ``_store_hidden_states``), and for rows that
  vLLM's dispatch does not give AITER's HIP ``rmsnorm`` or whose norm by it differed from ``main_norm``'s at their
  count's first call outside a capture.

Where the three layers' linears share the quantization, their K/V rows are one GEMM and their normed, rotated and
quantized K/V go into the three caches with one more launch (``AKLR_DISABLE=deepseek_v41_draft_context_layers@1.0``
leaves the layers to the loop above). vLLM's GEMM of a layer computes all of ``fused_wqa_wkv``'s 1792 rows, the
first 1280 (``wq_a``) thrown away; the route keeps one weight of the three layers' ``wkv`` rows of AITER's preshuffled
copies (whole 16-row blocks of it, so the same bytes) and their 32x32 block scales, padded with 256 more rows of the
first layer's to the same 1792 rows, so that vLLM's call (``rocm_mxfp8_block32_gemm``) runs the same tuned kernel of
the same M, N and K on it: each output element the same sum of the same products, a K/V column at another place.
``kernels.context_kv`` then does what ``kv_norm`` (AITER's 64-thread rmsnorm) and the K/V half of the insert do to
each layer's columns, in their order and rounding (the insert's compiled rotation included: each output one product
fused into the other's sum), a program a token and layer, into the caches' fp8_ds_mla layout: V4's (448 fp8 and 64
bf16 dims a token, 7 UE8M0 scales a token after the block's tokens), which the DSpark draft's caches are, or V4.1's
MXFP8 records. Both are compared with vLLM's calls on random rows at the first call outside a capture of each row
bucket (the rows' bit length: the GEMM is vLLM's call at the same M and the insert a program a token, so a bucket's
row counts run the same code, and a prompt's step, whose row count is new at nearly every such step, would wait for
the device at each; ``checks.verdict``), the insert into scratch caches of the same layout, byte by byte; vLLM's
loop runs where any byte differs, for a model whose layers do not read one rotation table, insert into uint8 caches
of one layout and block size, norm by AITER or split their linears the same way, and on a device other than gfx950
(the fp8 format the kernel writes).

``AKLR_DISABLE=deepseek_v41_draft_context_kv@1.0`` turns both routes off."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.deepseek_v41.step_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.step_prep.speculators import speculator

__all__ = ["LAYERS_ROUTE_ID", "ROUTE_ID"]

# what AKLR_DISABLE names the routes by, and the layers' one GEMM and one insert by
ROUTE_ID = "deepseek_v41_draft_context_kv@1.0"
LAYERS_ROUTE_ID = "deepseek_v41_draft_context_layers@1.0"
_VERSIONS = ("0.35.0",)
_DSPARK = "vllm.models.deepseek_v41.amd.dspark"
# rows of the one-time checks
_CHECK_ROWS = 32
# vLLM's DeepSeek-V4 K/V head dim
_HEAD_DIM = 512
# a token's bytes in an fp8_ds_mla cache block: V4.1's MXFP8 record, V4's (448 fp8, 64 bf16, then 8 scale bytes)
_TOKEN_BYTES = {True: 528, False: 584}
# by draft model: its layers' one GEMM's weight and scales with their norms' weights and epsilons, or None
_STACKED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _quantized(x: torch.Tensor):
    """``x`` as vLLM's MXFP8 linear quantizes it before AITER's GEMM (``rocm_mxfp8_block32_gemm_quant``)."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    data, scale = mxfp8_e4m3_quantize(x.reshape(-1, x.shape[-1]))
    return QuantizedActivation(data, scale, x.dtype, x.shape, kMxfp8Dynamic)


def _quantizes_then_gemms(linear) -> bool:
    """Whether ``linear`` of bf16 rows runs ``mxfp8_e4m3_quantize`` and then AITER's GEMM of its output, which it
    runs on a ``QuantizedActivation`` as is (``RocmDotScaledMxfp8LinearKernel.apply_weights``)."""
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import RocmDotScaledMxfp8LinearKernel
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

    return (
        takes_rocm_mxfp8_input(linear)
        and isinstance(getattr(linear.quant_method, "kernel", None), RocmDotScaledMxfp8LinearKernel)
        # 32x32 block scales (one scale row per 32 weight rows) with AITER's preshuffled weight
        and linear.weight_scale.shape[0] != linear.weight.shape[0]
        and getattr(linear, "weight_preshuffled", None) is not None
    )


def _takes_one_quantization(model, main_x: torch.Tensor) -> bool:
    linears = [layer.attn.fused_wqa_wkv for layer in model.layers]
    if not all(_quantizes_then_gemms(linear) for linear in linears):
        return False

    def same() -> bool:
        rows = torch.randn(_CHECK_ROWS, main_x.shape[-1], dtype=main_x.dtype, device=main_x.device)
        one = _quantized(rows)
        return all(torch.equal(linear(rows)[0], linear(one)[0]) for linear in linears)

    return bool(
        verdict(
            ("deepseek_v41_draft_wqa_wkv", id(model)), same, "DSpark draft fused_wqa_wkv of one MXFP8 copy"
        )
    )


def _stacked(model) -> SimpleNamespace | None:
    """The layers' one GEMM (their ``wkv`` rows of AITER's preshuffled weights, padded to a layer's rows, with their
    block scales) and their norms' weights and epsilons, made once for the model; None where the layers do not split
    their linears and caches alike (the same rows, a 16-row and 32-row multiple of a q_lora_rank, 512 K/V columns)."""
    if model in _STACKED:
        return _STACKED[model]
    if torch.cuda.is_current_stream_capturing():
        return None  # made outside a capture only (the model's eager call before it makes it)
    attns = [layer.attn for layer in model.layers]
    linears = [attn.fused_wqa_wkv for attn in attns]
    first = linears[0]
    rows, q_lora = first.weight.shape[0], attns[0].q_lora_rank
    made = None
    if (
        len(attns) * _HEAD_DIM <= rows
        and all(_quantizes_then_gemms(linear) for linear in linears)
        and all(
            attn.q_lora_rank == q_lora
            and attn.head_dim == _HEAD_DIM
            and linear.weight.shape == first.weight.shape
            and linear.weight_preshuffled.shape == first.weight.shape
            and linear.weight_scale.shape == first.weight_scale.shape
            and linear.weight_scale.dtype == first.weight_scale.dtype
            and attn.kv_norm.weight.shape == (_HEAD_DIM,)
            for attn, linear in zip(attns, linears, strict=True)
        )
        and q_lora % 32 == 0
        and rows == q_lora + _HEAD_DIM
        and first.weight_scale.shape[0] * 32 == rows
    ):
        pad = rows - len(attns) * _HEAD_DIM
        weight = torch.cat(
            [linear.weight_preshuffled[q_lora:] for linear in linears] + [first.weight_preshuffled[:pad]]
        )
        scale = torch.cat(
            [linear.weight_scale[q_lora // 32 :] for linear in linears] + [first.weight_scale[: pad // 32]]
        )
        made = SimpleNamespace(
            weight=weight,
            scale=scale,
            norms=torch.stack([attn.kv_norm.weight.data for attn in attns]),
            eps=torch.tensor(
                [attn.kv_norm.variance_epsilon for attn in attns], dtype=torch.float64, device=weight.device
            ),
        )
    _STACKED[model] = made
    return made


def _one_gemm(stacked, x) -> torch.Tensor:
    """The GEMM of the layers' ``wkv`` rows of the MXFP8 copy ``x``: layer l's K/V at columns ``512 l`` on."""
    from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import rocm_mxfp8_block32_gemm

    weight = stacked.weight
    return rocm_mxfp8_block32_gemm(
        x.data.reshape(-1, x.orig_shape[-1]), x.scale, weight, stacked.scale, x.orig_dtype, weight
    )


def _inserts_alike(layers, slots) -> tuple | None:
    """The layers' caches (as vLLM's insert views them), rotation table, block size and record layout (V4.1's MXFP8,
    or V4's) where one launch can insert their K/V as vLLM's insert does: uint8 fp8_ds_mla caches of one layout and
    block size, one rotation table, AITER's norm, on gfx950; else None."""
    import vllm.envs as envs
    from vllm import ir

    attns = [layer.attn for layer in layers]
    swa = [attn.swa_cache_layer for attn in attns]
    table = attns[0].rotary_emb.cos_sin_cache
    norm = attns[0].kv_norm
    if (
        any(slot is None or slot.dtype != torch.int64 or not slot.is_contiguous() for slot in slots)
        or any(
            attn.kv_mxfp8 != attns[0].kv_mxfp8
            or attn.rotary_emb.cos_sin_cache is not table
            or cache.kv_cache.dtype != torch.uint8
            or cache.block_size != swa[0].block_size
            or _blocks(cache, attn.kv_mxfp8) is None
            or attn.kv_norm.variance_size_override is not None
            or not attn.kv_norm.has_weight
            for attn, cache in zip(attns, swa, strict=True)
        )
        or envs.VLLM_BATCH_INVARIANT
        or table.dtype != torch.float32
        or table.dim() != 2
        or table.shape[1] != 64
        or not table.is_contiguous()
        or not torch.cuda.get_device_properties(table.device).gcnArchName.startswith("gfx950")
        or ir.ops.rms_norm.dispatch(
            table.new_empty((1, _HEAD_DIM), dtype=torch.bfloat16),
            norm.weight.data,
            norm.variance_epsilon,
            None,
        ).provider
        != "aiter"
    ):
        return None
    mxfp8 = attns[0].kv_mxfp8
    return [_blocks(cache, mxfp8) for cache in swa], table, swa[0].block_size, mxfp8


def _blocks(cache, mxfp8) -> torch.Tensor | None:
    """A layer's SWA cache as vLLM's insert takes it, a row of bytes a block (blocks at the cache's stride, which
    vLLM pads to a whole number of the compressed caches' records too), where each row holds the block's tokens of
    the layout (``mxfp8``: V4.1's, else V4's); else None."""
    kv = cache.kv_cache
    if kv.dim() < 2:
        return None
    try:
        rows = kv.view(kv.shape[0], -1)
    except RuntimeError:  # vLLM's own view of it would fail too
        return None
    if (
        mxfp8 not in _TOKEN_BYTES
        or rows.stride(1) != 1
        or rows.shape[1] < cache.block_size * _TOKEN_BYTES[mxfp8]
    ):
        return None
    return rows


def _scratch(caches, rows: int, block_size: int):
    """Caches of the layers' layout with the blocks ``rows`` slots take, and slot mappings into them (the last slot
    of a layer -1: no insert)."""
    blocks = (rows + block_size - 1) // block_size + 1
    scratch = [
        torch.zeros((blocks, cache.shape[1]), dtype=torch.uint8, device=cache.device) for cache in caches
    ]
    slots = []
    for _ in caches:
        slot = torch.randperm(blocks * block_size, device=caches[0].device)[:rows]
        slot[-1] = -1
        slots.append(slot)
    return scratch, slots


def _batched(model, x, positions, slots) -> bool | None:
    """Whether the layers' K/V of ``x`` (the MXFP8 copy) went into their caches with one GEMM and one insert: where
    the route is on, the model's layers take them alike, and both left vLLM's bytes at this row bucket's check."""
    if LAYERS_ROUTE_ID in env.disabled_contracts() or not hasattr(x, "orig_shape"):
        return False
    alike = _inserts_alike(model.layers, slots)
    stacked = _stacked(model) if alike is not None else None
    if stacked is None:
        return False
    caches, table, block_size, mxfp8 = alike
    rows = x.orig_shape[0]

    def same() -> bool:
        from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

        main_x = torch.randn(rows, x.orig_shape[-1], dtype=x.orig_dtype, device=table.device)
        one = _quantized(main_x)
        ours = _one_gemm(stacked, one)
        theirs = [layer.attn.fused_wqa_wkv(one)[0] for layer in model.layers]
        attns = [layer.attn for layer in model.layers]
        if not all(
            torch.equal(ours[:, i * _HEAD_DIM : (i + 1) * _HEAD_DIM], qr_kv[:, attn.q_lora_rank :])
            for i, (attn, qr_kv) in enumerate(zip(attns, theirs, strict=True))
        ):
            return False
        # the insert: vLLM's norm of each layer's columns of its own GEMM's rows, then its insert
        kv = torch.randn(rows, ours.shape[1], dtype=ours.dtype, device=ours.device)
        qr_kv = [torch.randn_like(t) for t in theirs]
        for i, (attn, t) in enumerate(zip(attns, qr_kv, strict=True)):
            t[:, attn.q_lora_rank :] = kv[:, i * _HEAD_DIM : (i + 1) * _HEAD_DIM]
        pos = torch.randint(0, table.shape[0], (rows,), device=table.device)
        scratch, scratch_slots = _scratch(caches, rows, block_size)

        def vllms() -> None:
            for attn, t, cache, slot in zip(attns, qr_kv, scratch, scratch_slots, strict=True):
                normed = attn.kv_norm(t[..., attn.q_lora_rank :])
                query = torch.zeros(
                    (rows, attn.n_local_heads, attn.head_dim), dtype=normed.dtype, device=normed.device
                )
                torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                    query,
                    normed,
                    cache,
                    slot,
                    pos,
                    table,
                    attn.padded_heads,
                    attn.eps,
                    block_size,
                    True,
                    mxfp8,
                )

        def ours_() -> None:
            kernels.context_kv(
                kv, stacked.norms, stacked.eps, pos, table, scratch, scratch_slots, block_size, mxfp8
            )

        return same_writes(scratch, vllms, ours_)

    if not verdict(
        ("deepseek_v41_draft_context_layers", id(model), rows.bit_length()),
        same,
        "DSpark draft layers' K/V in one GEMM and one insert",
    ):
        return False
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    kv = _one_gemm(stacked, x)
    kernels.context_kv(kv, stacked.norms, stacked.eps, positions, table, caches, slots, block_size, mxfp8)
    return True


@vllm_route(
    f"{_DSPARK}.DSparkDeepseekV4ForCausalLM.precompute_and_store_context_kv",
    f"{_DSPARK}.DSparkDeepseekV4Model.precompute_and_store_context_kv",
    versions=_VERSIONS,
)
def _precompute_and_store_context_kv(self, main_x, context_positions, context_slot_mappings=None):
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    layers = list(self.layers)
    slots = [None] * len(layers) if context_slot_mappings is None else context_slot_mappings
    if not isinstance(slots, (list, tuple)) or len(slots) != len(layers):
        return FallbackReason.OUT_OF_CONTRACT
    if any(
        slot is not None and layer.attn.swa_cache_layer.kv_cache.dtype != torch.uint8
        for layer, slot in zip(layers, slots)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    with torch.inference_mode():
        x = _quantized(main_x) if _takes_one_quantization(self, main_x) else main_x
        if main_x.dim() == 2 and _batched(self, x, context_positions, slots):
            return None
        for layer, slot in zip(layers, slots, strict=True):
            attn = layer.attn
            qr_kv, _ = attn.fused_wqa_wkv(x)
            kv = attn.kv_norm(qr_kv[..., attn.q_lora_rank :])
            if slot is not None:
                swa_cache = attn.swa_cache_layer.kv_cache
                # vLLM's _insert_context_kv of the uint8 cache, its query not zero-filled: the K/V never reads it
                query = torch.empty(
                    (kv.shape[0], attn.n_local_heads, attn.head_dim), dtype=kv.dtype, device=kv.device
                )
                torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                    query,
                    kv,
                    swa_cache.view(swa_cache.shape[0], -1),
                    slot,
                    context_positions,
                    attn.rotary_emb.cos_sin_cache,
                    attn.padded_heads,
                    attn.eps,
                    attn.swa_cache_layer.block_size,
                    True,
                    attn.kv_mxfp8,
                )
    return None


def _norms_into(norm, y: torch.Tensor, out: torch.Tensor) -> bool:
    """Whether AITER's ``rmsnorm`` writing ``out`` is ``norm(y)``: what vLLM's dispatch runs for ``y``, and at
    ``y``'s row count's first call outside a capture the same bytes on random rows."""
    import vllm.envs as envs
    from aiter.ops.rmsnorm import rmsnorm
    from vllm import ir

    if envs.VLLM_BATCH_INVARIANT or norm.variance_size_override is not None or not norm.has_weight:
        return False
    weight = norm.weight.data
    if (
        out.shape != y.shape
        or out.dtype != y.dtype
        or not out.is_contiguous()
        # rows AITER's rms_norm hands its HIP rmsnorm (vLLM's aiter provider takes 16-bit rows of the weight's dtype)
        or y.dim() != 2
        or y.element_size() != 2
        or y.shape[-1] > 8192
        or y.shape[-1] % 8
        or ir.ops.rms_norm.dispatch(y, weight, norm.variance_epsilon, None).provider != "aiter"
    ):
        return False

    def same() -> bool:
        rows = torch.randn_like(y)
        theirs = torch.empty_like(rows)
        rmsnorm(theirs, rows, weight, norm.variance_epsilon)
        return torch.equal(norm(rows), theirs)

    return bool(
        verdict(("deepseek_v41_draft_main_norm", id(norm), y.shape[0]), same, "DSpark draft main_norm")
    )


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator._prepare_graph_forward",
    f"{_DSPARK}.DSparkDeepseekV4ForCausalLM.combine_hidden_states",
    versions=_VERSIONS,
)
def _combine_hidden_states(self, aux_hidden_states):
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    spec = speculator(lambda spec: spec.model is self)
    staging = None if spec is None else spec._aux_staging
    aux = aux_hidden_states
    # the graph's rows: a head of the speculator's staging
    if (
        staging is None
        or aux.data_ptr() != staging.data_ptr()
        or aux.stride() != staging.stride()
        or aux.shape[1:] != staging.shape[1:]
        or aux.shape[0] > staging.shape[0]
    ):
        return FallbackReason.OUT_OF_CONTRACT
    from aiter.ops.rmsnorm import rmsnorm

    model = self.model
    y = model.main_proj(aux)
    out = spec.hidden_states[: aux.shape[0]]
    norm = model.main_norm
    if not _norms_into(norm, y, out):
        return norm(y)
    rmsnorm(out, y, norm.weight.data, norm.variance_epsilon)
    return out
