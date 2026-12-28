# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1 DSA layers under decode context parallelism: their front as one launch (kimik3_dsa_front) on SGLang
1.0.0's own path, inside post_attn_route's routed steps. The launch is a layer's attention-residual read, latent
projections, this rank's heads of q_b and the absorb (every rank's heads exchanged in the launch), the indexer's
projections, key store and query quantization, and the output gate; SGLang's indexer scores with them, SGLang's core
attends, and post_attn follows as for every routed layer.

Which step shapes take it is decided as post_attn_route decides: before any graph is captured, alike on every rank.
Within a routed step a layer takes it by the layer's, the stream's and the step's state alone, which every rank reads
alike; where it does not, the layer's attention is SGLang's own. No module is replaced and no class changes: the
launch's gate and indexer results are handed to the layer's own methods for this one call.

The launch's workgroups wait for one another, so it needs a stream with every CU and no other kernel of that kind
beside it: SGLang 1.0.0 on HIP gives Kimi-K3.1's layers no side stream (kimi_k3.py, ``alt_streams``).
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from typing import Any

__all__ = [
    "call_args",
    "core",
    "declines",
    "default_kernel",
    "dsa_layers",
    "launch_each_variant",
    "outputs",
    "prepare_each_variant",
    "step_reason",
]

_LOGGER = logging.getLogger(__name__)

HIDDEN, Q_LORA, KV_LORA, ROPE, NOPE = 7168, 1536, 512, 64, 128
HEADS, INDEXER_HEADS, INDEXER_DIM = 96, 32, 128


def default_kernel() -> Callable:
    """kimik3_dsa_front. Where no schema of it is served, every width is declined and the DSA layers' attention
    stays SGLang's."""
    from aklr.plugins.sglang.models.kimi_k3.k31_dsa_front.api import kimik3_dsa_front

    return kimik3_dsa_front


def call_args(layer: Any, tp_size: int) -> dict | None:
    """``layer``'s own tensors by kimik3_dsa_front's names, or None for a layer the launch does not take: one
    without an indexer, one whose decode context parallelism does not span the ``tp_size`` ranks, or one that is not as
    the launch reads it (bf16 fused_qkv_a, q_b, g_proj and w_kc, the merged [wk | weights_proj] GEMM and wq_b in bf16,
    a LayerNorm k_norm with fp32 parameters, no rotary embedding)."""
    import torch

    attn = layer.self_attn
    indexer = getattr(attn, "indexer", None)
    prologue = getattr(indexer, "rocm_nope_prologue", None)
    if indexer is None or prologue is None or getattr(attn, "dcp_size", 1) != tp_size:
        return None
    qkv_a = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    q_b, g_proj = getattr(attn, "q_b_proj", None), getattr(attn, "g_proj", None)
    w_kc, wq_b = getattr(attn, "w_kc", None), getattr(indexer, "wq_b", None)
    k_gate, k_norm = getattr(prologue, "k_gate_weight", None), getattr(indexer, "k_norm", None)
    if (
        None in (qkv_a, q_b, g_proj, w_kc, wq_b, k_gate, k_norm)
        or getattr(attn, "rotary_emb", None) is not None
    ):
        return None
    bf16 = (qkv_a.weight, q_b.weight, g_proj.weight, w_kc, k_gate, wq_b.weight)
    if any(not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 for w in bf16):
        return None
    norm = (getattr(k_norm, "weight", None), getattr(k_norm, "bias", None))
    if any(not isinstance(w, torch.Tensor) or w.dtype != torch.float32 for w in norm):
        return None
    if tuple(k_gate.shape) != (INDEXER_DIM + INDEXER_HEADS, HIDDEN):
        return None
    return {
        "res_proj_weight": layer.self_attention_res_proj.weight.view(-1),
        "res_norm_weight": layer.self_attention_res_norm.weight,
        "in_norm_weight": layer.input_layernorm.weight,
        "qkv_a_weight": qkv_a.weight,
        "q_a_norm_weight": attn.q_a_layernorm.weight,
        "kv_a_norm_weight": attn.kv_a_layernorm.weight,
        "q_b_weight": q_b.weight,
        "kc_weight": w_kc.transpose(1, 2).contiguous(),
        "g_weight": g_proj.weight,
        "k_gate_weight": k_gate,
        "wq_b_weight": wq_b.weight,
        "k_norm_weight": k_norm.weight,
        "k_norm_bias": k_norm.bias,
        "eps": layer.input_layernorm.variance_epsilon,
        "k_norm_eps": k_norm.variance_epsilon,
    }


def dsa_layers(covered: dict[int, Any], tp_size: int) -> dict[int, tuple[Any, dict]]:
    """{index: (layer, the launch's per-layer arguments)} of the covered layers the launch takes."""
    found = {i: (layer, call_args(layer, tp_size)) for i, layer in covered.items()}
    return {i: (layer, args) for i, (layer, args) in found.items() if args is not None}


def outputs(rows: int, device) -> dict:
    """A call's outputs at ``rows``, empty: the gathered query as the core takes it (the absorbed nope and the rope
    part), the normed q latent and the layer's normed input (the indexer's arguments), the KV write's rows, the output
    gate and the indexer's quantized query and head weights."""
    import torch

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device=device)

    return {
        "q_nope": empty(rows, HEADS, KV_LORA),
        "q_pe": empty(rows, HEADS, ROPE),
        "q_latent": empty(rows, Q_LORA),
        "x": empty(rows, HIDDEN),
        "k_nope": empty(rows, KV_LORA),
        "k_pe": empty(rows, ROPE),
        "gate": empty(rows, HEADS * NOPE // 8),
        "q_fp8": empty(rows, INDEXER_HEADS, INDEXER_DIM, dtype=torch.float8_e4m3fn),
        "head_weights": empty(rows, INDEXER_HEADS, dtype=torch.float32),
    }


def _variant_calls(layers: dict, rows: int, tp_size: int, max_bank_blocks: int):
    """(name, call) of every (bank rows read, starting block) the DSA layers have, at ``rows``; every rank in the same
    order. The index cache is a stand-in of one page a token and the slots are 0 (sglang's padding, no rank's), so a
    warm-up launch stores no key."""
    import torch

    _, args = layers[min(layers)]
    weight = args["qkv_a_weight"]
    device = weight.device
    variants = sorted({(layer.prev_valid_blocks, layer.is_block_write_layer) for layer, _ in layers.values()})
    for n_blocks, write_bank in variants:
        name = f"{rows} rows, {n_blocks} bank rows{', starting a block' if write_bank else ''}"
        yield (
            name,
            {
                "prefix": torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=device),
                "bank": torch.zeros(rows, max_bank_blocks, HIDDEN, dtype=torch.bfloat16, device=device),
                "n_blocks": n_blocks,
                "write_bank": write_bank,
                "tp_size": tp_size,
                "out_cache_loc": torch.zeros(rows, dtype=torch.int64, device=device),
                "index_k_cache": torch.zeros(
                    rows, 64, INDEXER_DIM + 4, dtype=torch.uint8, device=device
                ).view(torch.float8_e4m3fn),
                **outputs(rows, device),
                **args,
            },
        )


def declines(
    layers: dict, served: frozenset, kernel: Callable, tp_size: int, max_bank_blocks: int
) -> dict[tuple[int, int], str]:
    """The step shapes this rank's dispatcher does not serve for every variant, with why. Nothing is launched."""
    declined = {}
    for shape in sorted(served):
        try:
            for name, call in _variant_calls(layers, shape[1], tp_size, max_bank_blocks):
                if (reason := kernel.fallback_reason(**call)) is not None:
                    declined[shape] = f"{name}: {reason.value}"
                    break
        except Exception as e:  # raised here, it would leave the other ranks in the gather
            declined[shape] = f"{shape[1]} rows: {e!r}"
    return declined


def prepare_each_variant(
    layers: dict, served: frozenset, kernel: Callable, tp_size: int, max_bank_blocks: int
) -> tuple[str | None, dict]:
    """Every (rows, bank rows, starting block) compiled and this rank's own buffers built, launching nothing and
    calling on no other rank: (what it raised, else None; {kernel module: this rank's offer to its ``connect``}), for
    the caller to gather and ``connect`` before ``launch_each_variant``."""
    offers, name = {}, "setup"
    try:
        for _, rows in sorted(served):
            for name, call in _variant_calls(layers, rows, tp_size, max_bank_blocks):
                module = sys.modules[kernel.serving(**call).misc["module_name"]]
                offers[module.__name__] = module.prepare(**call)
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return f"{name}: prepare raised {e!r}", {}
    return None, offers


def launch_each_variant(
    layers: dict, served: frozenset, kernel: Callable, tp_size: int, max_bank_blocks: int
) -> tuple[str, str] | None:
    """Every (rows, bank rows, starting block) once, outside any capture, after every rank has compiled and connected.
    Collective; (the launch it stopped at, what it raised or declined there), else None."""
    from aklr.core.runtime.dispatch import FallbackReason

    name = "setup"
    try:
        for _, rows in sorted(served):
            for name, call in _variant_calls(layers, rows, tp_size, max_bank_blocks):
                if isinstance(out := kernel(**call), FallbackReason):
                    return name, f"{name}: {out.value}"
    except Exception as e:
        return name, f"{name}: warm-up raised {e!r}"
    return None


def step_reason(attn: Any, x: Any, forward_batch: Any, tp_size: int) -> str | None:
    """Why the launch does not take this step: not the DCP decode phase with the query replicated on SGLang's ROCm MLA
    path, or an indexer call that would not reach its NoPE prologue, where the launch's results are handed in."""
    from sglang.srt.layers.attention.dsa import dsa_indexer
    from sglang.srt.models.deepseek_v2 import AttnForwardMethod
    from sglang.srt.runtime_context import get_parallel

    from aklr.plugins.sglang.layers.dsa_indexer.api import nope_prologue_takes

    if not attn.is_dcp_q_replicate_phase(forward_batch) or not attn.is_dcp_mla_decode_phase(forward_batch):
        return "not the DCP decode phase with the query replicated"
    if attn.q_b_proj_qrep_weight is None or attn.w_kc_qrep is None:
        return "the query is not replicated"
    # SGLang's dispatch, which also stamps the attention backend the core reads
    if attn.dispatch_attn_forward_method(forward_batch) != AttnForwardMethod.MLA_ROCM:
        return "not SGLang's ROCm MLA path"
    if not attn.should_run_indexer(None):
        return "a layer that reuses another's top-k"
    # the launch's path calls the indexer and the core itself and hands no top-k on
    if getattr(attn, "next_skip_topk", None):
        return "a layer whose top-k the next one reuses"
    rank = get_parallel().tp_rank
    if dsa_indexer._index_k_dcp() != (tp_size, rank):
        return "the index-K shard is not this rank of the group"
    return nope_prologue_takes(attn.indexer, x, forward_batch)


def core(
    layer: Any,
    args: dict,
    kernel: Callable,
    hand: Any,
    bank: Any,
    hidden_states: Any,
    forward_batch: Any,
    positions: Any,
    zero_allocator: Any,
    capture_gathered: Any,
    rows: int,
    tp_size: int,
) -> Any:
    """o_proj's input by the launch, SGLang's indexer scoring and SGLang's core, or None where the step's state keeps
    it off. ``hand`` is the layer's o_proj handover, which keeps what the core hands o_proj."""
    import torch
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

    from aklr.core.runtime.dispatch import FallbackReason
    from aklr.plugins.sglang.layers.dsa_indexer.api import hand_nope_result, index_k_pages, take_nope_result
    from aklr.plugins.sglang.models.kimi_k3.api import hand_output_gate

    attn, stream = layer.self_attn, residual_batch.stream_of(forward_batch)
    if (
        capture_gathered is not None
        or not isinstance(hidden_states, torch.Tensor)
        or stream.pending is not None
        or stream.residual is not hidden_states
        or hidden_states.shape[0] != rows
        or bank.num_valid_blocks != layer.prev_valid_blocks
    ):
        return None
    if (reason := step_reason(attn, hidden_states, forward_batch, tp_size)) is not None:
        _LOGGER.debug("aklr Kimi-K3.1 dsa_front route: layer %s stays SGLang's: %s", layer.layer_idx, reason)
        return None
    pages, invalidate = index_k_pages(attn.layer_id)
    if pages is None:
        return None
    out = outputs(rows, hidden_states.device)
    call = {
        "prefix": hidden_states,
        "bank": bank.block_residual,
        "n_blocks": layer.prev_valid_blocks,
        "write_bank": layer.is_block_write_layer,
        "tp_size": tp_size,
        "out_cache_loc": forward_batch.out_cache_loc[:rows],
        "index_k_cache": pages,
        **out,
        **args,
    }
    if kernel.fallback_reason(**call) is not None:
        return None
    invalidate()
    if isinstance(launched := kernel(**call), FallbackReason):
        raise RuntimeError(
            f"Kimi-K3.1 dsa_front: layer {layer.layer_idx} fell back inside a step: {launched.value}"
        )
    # what the attention boundary's read leaves: the stream written, none where the layer banked it
    if layer.is_block_write_layer:
        bank._count_write(None)
        residual_batch.set_written(None, forward_batch)
    hand_output_gate(attn, out["gate"])
    # SGLang's indexer scores against the index-K cache the launch wrote; its prologue takes the launch's quantized
    # query and head weights instead of computing them
    hand_nope_result(attn.indexer, out["q_fp8"], out["head_weights"])
    topk_indices = attn.indexer(
        x=out["x"],
        q_lora=out["q_latent"],
        positions=positions,
        forward_batch=forward_batch,
        layer_id=attn.layer_id,
    )
    if take_nope_result(attn.indexer) is not None:
        raise RuntimeError(
            f"Kimi-K3.1 dsa_front: layer {layer.layer_idx}'s indexer did not take the launch's query"
        )
    hand.armed = True
    try:
        attn.forward_absorb_rocm_core(
            out["q_pe"], out["k_pe"].unsqueeze(1), out["q_nope"], out["k_nope"].unsqueeze(1), forward_batch,
            zero_allocator, positions, topk_indices, None, None,
        )  # fmt: skip
    finally:
        hand.armed = False
    taken, hand.core = hand.core, None
    if taken is None:
        raise RuntimeError(f"Kimi-K3.1 dsa_front: layer {layer.layer_idx}'s core did not reach o_proj")
    return taken
