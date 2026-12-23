# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.attention.mla_attention import MLACommonDecodeMetadata, MLACommonMetadata
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper

from aklr.core.runtime import select
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.mla import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.mla.MultiHeadLatentAttentionWrapper", version="==0.35.0"
)
class AklrMultiHeadLatentAttentionWrapper(MultiHeadLatentAttentionWrapper):  # type: ignore[misc]  # vLLM's class
    """vLLM's MultiHeadLatentAttentionWrapper with its forward served by AKLR in an eager decode step of
    dense MLA on one GPU (step_call): the kernel picked for the step, else vLLM's own forward. vLLM's
    forward runs any other call, and every compiled one, which keeps the compiler's attention boundary.
    """

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        call = None
        if not torch.compiler.is_compiling() and llama_4_scaling is None and not skip_o_proj:
            call = step_call(self, positions, hidden_states)
        choice = None if call is None else select(operator.MultiHeadLatentAttention, (), call)
        if call is None or choice is None:
            return MultiHeadLatentAttentionWrapper.forward(
                self, positions, hidden_states, llama_4_scaling, skip_o_proj
            )
        output = choice.run(**call)
        if isinstance(output, tuple):  # a kernel may return its one output bare or as a tuple of one
            (output,) = output
        return output


def step_call(layer: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> dict[str, Any] | None:
    """The operator's inputs for this call of layer.forward, read from the layer and the current forward
    context: vLLM's own tensors, no copies. None for a call the operator does not take, decided before
    anything is written.

    The step's metadata must be vLLM's common MLA metadata itself, as Triton MLA builds it: a backend's
    own subclass may hold other values under the same names, as AITER MLA's seq_lens padded for its
    kernel. Any other backend's call is left to vLLM.
    """
    if not _supported_layer(layer) or not is_forward_context_available():
        return None
    attention = layer.mla_attn
    context = get_forward_context()
    if not isinstance(context.attn_metadata, dict) or not isinstance(context.slot_mapping, dict):
        return None
    metadata: Any = context.attn_metadata.get(attention.layer_name)
    slot_mapping = context.slot_mapping.get(attention.layer_name)
    rows = hidden_states.shape[0]
    decode: Any = getattr(metadata, "decode", None)
    if (
        type(metadata) is not MLACommonMetadata
        or type(decode) is not MLACommonDecodeMetadata
        or not isinstance(decode.block_table, torch.Tensor)
        or not isinstance(decode.seq_lens, torch.Tensor)
        or not isinstance(slot_mapping, torch.Tensor)
        or metadata.num_prefills != 0
        or metadata.num_decodes != rows
        or metadata.num_decode_tokens != rows
        or getattr(metadata, "shardq", None) is not None
        or decode.dcp_tot_seq_lens is not None
        or decode.block_table.shape[0] != rows
        or decode.seq_lens.shape != (rows,)
        or slot_mapping.shape != (rows,)
    ):
        return None
    q_lora = layer.q_lora_rank is not None
    rotary = layer.rotary_emb
    return {
        "positions": positions,
        "hidden_states": hidden_states,
        "a_weight": (layer.fused_qkv_a_proj if q_lora else layer.kv_a_proj_with_mqa).weight,
        "q_weight": (layer.q_b_proj if q_lora else layer.q_proj).weight,
        "kv_a_norm_weight": layer.kv_a_layernorm.weight,
        "kv_b_weight": layer.kv_b_proj.weight,
        "o_weight": layer.o_proj.weight,
        "cos_sin_cache": rotary.cos_sin_cache,
        "kv_cache": attention.kv_cache,
        "slot_mapping": slot_mapping,
        "block_table": decode.block_table,
        "seq_lens": decode.seq_lens,
        "num_heads": layer.num_heads,
        "qk_nope_head_dim": layer.qk_nope_head_dim,
        "qk_rope_head_dim": layer.qk_rope_head_dim,
        "v_head_dim": layer.v_head_dim,
        "scale": float(attention.impl.scale),
        "eps": layer.kv_a_layernorm.variance_epsilon,
        "is_neox_style": rotary.is_neox_style,
        "rotary_class": _vllm_class_name(rotary),
        "q_a_norm_weight": layer.q_a_layernorm.weight if q_lora else None,
    }


def _supported_layer(layer: Any) -> bool:
    """Whether the layer is dense MLA as DeepseekV2MLAAttention builds it on one GPU: unquantized
    projections without bias, no sparse indexer, gate or context parallelism, a rotary embedding of the
    query's whole rotary part, both norms of one eps, and its own bf16 KV cache.

    A module or attribute the layer lacks, as another builder or vLLM version may leave out, leaves the
    call to vLLM.
    """
    attention = getattr(layer, "mla_attn", None)
    q_lora_rank = getattr(layer, "q_lora_rank", None)
    q_lora = q_lora_rank is not None
    sizes = [
        getattr(layer, name, None)
        for name in ("num_heads", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    ]
    projections = [
        getattr(layer, "fused_qkv_a_proj" if q_lora else "kv_a_proj_with_mqa", None),
        getattr(layer, "q_b_proj" if q_lora else "q_proj", None),
        getattr(layer, "kv_b_proj", None),
        getattr(layer, "o_proj", None),
    ]
    norms = [
        getattr(layer, "kv_a_layernorm", None),
        *([getattr(layer, "q_a_layernorm", None)] if q_lora else []),
    ]
    eps = getattr(norms[0], "variance_epsilon", None)
    rotary = getattr(layer, "rotary_emb", None)
    kv_cache = getattr(attention, "kv_cache", None)
    return (
        attention is not None
        and isinstance(getattr(attention, "layer_name", None), str)
        and hasattr(layer, "q_lora_rank")
        and (q_lora_rank is None or isinstance(q_lora_rank, int))
        and all(isinstance(size, int) for size in sizes)
        and not getattr(layer, "is_sparse", True)
        and getattr(layer, "indexer", None) is None
        and getattr(layer, "g_proj", None) is None
        and not getattr(layer, "dcp_q_replicate", True)
        and all(
            isinstance(getattr(projection, "quant_method", None), UnquantizedLinearMethod)
            and isinstance(getattr(projection, "weight", None), torch.Tensor)
            and getattr(projection, "bias", None) is None
            and getattr(projection, "tp_size", 1) == 1
            for projection in projections
        )
        and all(
            getattr(norm, "has_weight", False)
            and isinstance(getattr(norm, "weight", None), torch.Tensor)
            and eps is not None
            and getattr(norm, "variance_epsilon", None) == eps
            for norm in norms
        )
        and rotary is not None
        and _vllm_class_name(rotary) in operator.ROTARY_CLASSES
        and isinstance(getattr(rotary, "cos_sin_cache", None), torch.Tensor)
        and isinstance(getattr(rotary, "is_neox_style", None), bool)
        and getattr(rotary, "rotary_dim", None) == getattr(rotary, "head_size", None) == sizes[2]
        and getattr(attention, "kv_cache_dtype", None) == "auto"
        and getattr(attention, "kv_sharing_target_layer_name", None) is None
        and getattr(attention, "hisparse_cache", None) is None
        and getattr(attention, "dcp_manager", None) is None
        and isinstance(getattr(getattr(attention, "impl", None), "scale", None), float | int)
        and isinstance(kv_cache, torch.Tensor)
        and kv_cache.dtype == torch.bfloat16
        and kv_cache.dim() == 3
    )


def _vllm_class_name(module: Any) -> str:
    """The name of the vLLM class module is, or AKLR's subclass of which it is."""
    return next(cls.__name__ for cls in type(module).__mro__ if cls.__module__.startswith("vllm."))
