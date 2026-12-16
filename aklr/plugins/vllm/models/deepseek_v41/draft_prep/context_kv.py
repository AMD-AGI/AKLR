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

``AKLR_DISABLE=deepseek_v41_draft_context_kv@1.0`` turns both routes off."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.deepseek_v41.draft_prep.checks import verdict
from aklr.plugins.vllm.models.deepseek_v41.draft_prep.speculators import speculator

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the routes by
ROUTE_ID = "deepseek_v41_draft_context_kv@1.0"
_VERSIONS = ("0.35.0",)
_DSPARK = "vllm.models.deepseek_v41.amd.dspark"
# rows of the one-time checks
_CHECK_ROWS = 32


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
