# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline, aiter_on, rms_norm


class KimiK3MLAFrontBaseline(KimiK3TpBaseline):
    """What vLLM launches for the front of an MLA layer with AITER's attention over an FP8 cache."""

    def run(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        q_b_weight: torch.Tensor,
        w_uk: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        query_heads: int,
    ) -> tuple[torch.Tensor, ...]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            import vllm.model_executor.layers.mla  # noqa: F401 - registers the op of the two norms
            from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

            weights = (res_norm_weight, res_qk_weight, input_norm_weight)
            x = _residual(prefix, delta, blocks, weights, num_blocks, write_block, eps)
            projected = _project(x, qkv_weight)
            q_c, kv, k_pe, gate = _split(projected, q_norm_weight, kv_norm_weight, q_b_weight, w_uk)
            q_c, kv = torch.ops.vllm.fused_mla_dual_rms_norm(q_c, q_norm_weight, kv, kv_norm_weight, eps, eps)
            query = self._query(_project(q_c, q_b_weight), w_uk, "fp8_e4m3")
            query = AiterMLAHelper.get_mla_padded_q(query.shape[1], query, target_heads=query_heads)
            return query, kv, k_pe, gate

    def _query(self, q: torch.Tensor, w_uk: torch.Tensor, kv_cache_dtype: str) -> torch.Tensor:
        """MLAAttention's query of every rank's heads."""
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention

        heads, latent, nope = w_uk.shape
        attention = SimpleNamespace(
            kv_cache_dtype=kv_cache_dtype,
            kv_lora_rank=latent,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=q.shape[1] // heads - nope,
            q_pad_num_heads=None,
            is_aiter_triton_fp4_bmm_enabled=False,
            is_aiter_triton_fp8_bmm_enabled=False,
            is_amx_bmm_enabled=False,
            use_pcp=False,
            W_UK_T=w_uk.transpose(1, 2),
            impl=SimpleNamespace(supports_quant_query_input=True, dcp_world_size=dist.get_world_size()),
            dcp_manager=SimpleNamespace(query_gather=functools.partial(type(self).group.all_gather, dim=1)),
            _apply_lora_projection=lambda *inputs, **named: None,
            _decode_concat_quant_fp8_op=_quant(),
            _q_scale=_one(q.device),
        )
        return MLAAttention._prepare_mqa_query(  # type: ignore[no-any-return]  # vLLM's
            attention, q.view(len(q), heads, -1), qrep_decode=False
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections."""
        weights = sum(inputs[name].numel() for name in ("qkv_weight", "q_b_weight", "w_uk"))
        return {"TFLOPS": 2 * len(inputs["prefix"]) * weights / ms / 1e9}


class KimiK3DSAFrontBaseline(KimiK3MLAFrontBaseline):
    """What vLLM launches for the front of a DSA layer with AITER's sparse attention."""

    def run(  # type: ignore[override]  # the other operator's inputs
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        q_b_weight: torch.Tensor,
        w_uk: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        query_heads: int,
        gate_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        with aiter_on():
            weights = (res_norm_weight, res_qk_weight, input_norm_weight)
            x = _residual(prefix, delta, blocks, weights, num_blocks, write_block, eps)
            q_c, kv, k_pe, _ = _split(
                _project(x, qkv_weight), q_norm_weight, kv_norm_weight, q_b_weight, w_uk
            )
            q_c, kv = rms_norm(q_c, q_norm_weight, eps), rms_norm(kv, kv_norm_weight, eps)
            # AITER's sparse attention takes a bf16 query, as over a cache that is not quantized
            query = self._query(_project(q_c, q_b_weight), w_uk, "auto")
            return query, kv, k_pe, _project(x, gate_weight), q_c, x

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections."""
        weights = sum(inputs[name].numel() for name in ("qkv_weight", "q_b_weight", "w_uk", "gate_weight"))
        return {"TFLOPS": 2 * len(inputs["prefix"]) * weights / ms / 1e9}


def _residual(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    blocks: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_blocks: int,
    write_block: bool,
    eps: float,
) -> torch.Tensor:
    # on use: AKLR also loads without vLLM
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    write_idx = num_blocks if write_block else -1
    return attn_res(  # type: ignore[no-any-return]  # vLLM's
        prefix, delta, blocks, *weights, num_blocks, write_idx, eps, eps
    )


def _project(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    return dispatch_unquantized_gemm()(None, rows, weight, None)  # type: ignore[no-any-return]  # vLLM's


def _split(
    projected: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    q_b_weight: torch.Tensor,
    w_uk: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """The columns for q_c, for the KV latent, its rope and what comes after."""
    rope = len(q_b_weight) // len(w_uk) - w_uk.shape[2]
    q_latent, latent = len(q_norm_weight), len(kv_norm_weight)
    return projected.split((q_latent, latent, rope, projected.shape[1] - q_latent - latent - rope), dim=-1)


@functools.cache
def _quant() -> Any:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.mla_attention import _DecodeConcatQuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    with set_current_vllm_config(VllmConfig()):
        return _DecodeConcatQuantFP8(static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True)


@functools.cache
def _one(device: torch.device) -> torch.Tensor:
    """The scale of the query of a checkpoint without one."""
    return torch.ones((), device=device)
