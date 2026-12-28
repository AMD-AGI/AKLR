# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's monokernel spec (RFC sgl-project/sglang#43949). In a routed DSpark verify step each MoE layer runs
its attention up to o_proj's input, then one launch, ``kimik3_post_attn``: o_proj and the group's sum, the MLP
side's read of the attention-residual bank, the latent MoE and the group's sums. A KDA layer's attention is one
launch too, ``kimik3_kda_front`` (the attention side's read of the bank, the in-projections, the convolution, the
delta rule and the gated norm), where the stream entering it is written and AKLR serves the op. An MLA layer's
front under decode context parallelism is one launch, ``kimik3_mla_front`` (the attention side's read of the bank,
fused_qkv_a, the norms, the heads' q_b and absorb, every rank's heads packed for the fp8 verify kernel, the KV write's
float8 rows and the output gate), whose query and gate SGLang's DCP target verify and o_proj take as they are
(``hand_mla_front``); the rest of its attention is SGLang's. A layer's attention otherwise is SGLang's own. The embedding, the dense layer 0, the final read and the
head stay SGLang's, as does every other step.

SGLang's forward stays in place: each covered layer's ``forward`` is wrapped, and takes the launches only inside a
routed step (``_Built.forward`` says which). ``kimik3_post_attn`` starts where o_proj would run: after SGLang's
attention the layer's o_proj hands its input over (``HandOver``, its quant method's apply) instead of projecting it.

Kimi-K3.1 (``SPEC_K31``) has Kimi-K3's KDA and MoE layers, so ``kimik3_post_attn`` takes its MoE layers in a DFLASH
verify step of 5-token chains; its full-attention layers are DSA ones (an indexer), whose attention stays SGLang's. On
gfx950 SGLang 1.0.0 merges a KDA layer's in-projections into one zero-padded weight (``_qkvgbfa_layer``), whose
``[q, k, v, g]`` and ``[f_a, b, pad]`` views match ``kimik3_kda_front``'s two inputs (``front_call_args``)."""

from __future__ import annotations

import copy
import logging
import os
import sys

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from aklr.plugins.sglang.monokernels.kimik3 import HF_CONFIG

_LOGGER = logging.getLogger(__name__)

# the rows of a routed step: DSpark's verify of one or two requests, 8 draft tokens each; SGLang's forward runs
# the others
ROWS = (8, 16)
# Kimi-K3.1's: DFLASH's verify of one or two requests at 5 tokens each (the daily recipe's block size), or of one
# request at 8 (InferenceX's concurrency-1 agentic cell)
ROWS_K31 = (5, 8, 10)
TP_SIZES = (8,)
# one workgroup a CU on MI355X
RESIDENT_BLOCKS = 256
# the bank rows the launch's read mixes at most
MAX_BLOCKS = 8

# what a layer's launch is built for (``variant``): the bank rows its MLP side reads, and whether it started a
# block. The bank's first row is the embedding, so a layer that starts a block reads two rows at least: 15 in all,
# a schema file each
VARIANTS = tuple(
    (n_blocks, new_block)
    for n_blocks in range(1, MAX_BLOCKS + 1)
    for new_block in (False, True)
    if not (new_block and n_blocks == 1)
)

# SGLang reads the kind alone, and wants a bound with it. The contract bounds the launch against its reference
# (the layer's out at 30 dB); a launch and SGLang's own layer, both within that, are this close
NUMERICS = Numerics(NumericsKind.TOLERANCE, {"layer.out.rel": 0.06})


def config_disable_reasons(cfg, hf_config) -> list[str]:
    """Before load: the checks ``Requirements`` cannot state. Kimi-K3's shapes are on its text config."""
    text = getattr(hf_config, "text_config", None) or hf_config
    value = text.get if isinstance(text, dict) else lambda key, default=None: getattr(text, key, default)
    reasons = [
        f"needs Kimi-K3's {key} = {want!r}, got {value(key)!r}"
        for key, want in HF_CONFIG.items()
        if value(key) != want
    ]
    if os.environ.get("SGLANG_AITER_K3_OPT", "").lower() not in ("1", "true"):
        reasons.append("needs SGLANG_AITER_K3_OPT=1")
    return reasons


def _covered(backbone) -> dict:
    """The layers a launch replaces from o_proj on: those with the latent MoE."""
    return {i: layer for i, layer in enumerate(backbone.layers) if hasattr(layer.mlp, "experts")}


# SGLang 1.0.0 on gfx950 with AITER emits the MoE's merged front in fp32 (``_front_fp32``: the router reads exact logits and
# the correction bias is not rounded). The launch does not read SGLang's front: it computes its own from the layer's weights,
# the router's logits in fp32 and the correction bias added in fp32 (kimik3_post_attn's contract), as 1.0.0's fp32 front gives
# them; so the clause, which the shared kimi_k3_latent_moe route needs of the front it takes, does not gate the launch. It is
# named by ``moe_unmet`` all the same. 1.0.0 takes the shared experts' gate and up into SiTU in fp32, and so does the
# launch.
FRONT_FP32 = "a bf16 front (_front_fp32 is set)"


A8W4 = "a8w4's gate-up-interleaved weights"
TOPK = "sigmoid routing with a bias over one group"
EXPERTS = "SiTU experts on aiter's fused_moe over MXFP4"


def route_clauses() -> dict:
    """The MoE's clauses the shared K3 route's module decides, by name: each a check of the MoE that says the clause
    does not hold. Public as the seam the tests stand in for: the route's helpers it calls are private to that module,
    and a test may not name them (the tests-scope hook)."""
    from aklr.plugins.sglang.models.kimi_k3 import api

    return {
        A8W4: lambda moe: not api._a8w4(),
        TOPK: lambda moe: bool(api._topk_falls_back(moe.topk)),
        EXPERTS: lambda moe: bool(api._experts_fall_back(moe.experts)),
    }


def moe_unmet(moe) -> list[str]:
    """Which clauses of the MoE the launch needs do not hold on ``moe``, each named by what it needs (the clauses of
    ``latent_moe_falls_back``, SGLang 1.0.0's fp32 front included: ``layer_reasons`` lets that one through). A clause that
    cannot be read (a field SGLang's MoE layer lacks, a module this SGLang does not have) is named too, with the error.
    """

    def ar_fusion():
        from sglang.srt.layers.communication import k3_ar_fusion

        return bool(k3_ar_fusion.enabled())

    def ep_size():
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().moe_ep_size

    clauses = (
        ("the fused front eligible", lambda: not moe._eligible_for_fused_front),
        (FRONT_FP32, lambda: bool(moe._front_fp32)),
        ("the merged front weight", lambda: moe._front_w is None),
        (
            "the front's sizes (shared gate-up, experts, latent)",
            lambda: (
                tuple(moe._front_sizes)
                != (
                    2 * moe.shared_experts.down_proj.weight.shape[1],
                    moe.experts.num_experts,
                    moe.moe_hidden_size,
                )
            ),
        ),
        ("no K3 all-reduce fusion", ar_fusion),
        (A8W4, lambda: route_clauses()[A8W4](moe)),
        ("expert parallelism of 1", lambda: ep_size() != 1),
        ("shared experts", lambda: moe.num_shared_experts is None),
        (
            "SituAndMul on the shared experts",
            lambda: type(moe.shared_experts.act_fn).__name__ != "SituAndMul",
        ),
        (
            "SiTU 4 / 25 on the shared experts",
            lambda: (moe.shared_experts.act_fn.beta, moe.shared_experts.act_fn.linear_beta) != (4.0, 25.0),
        ),
        (
            "the shared down projection in the front's dtype",
            lambda: (
                moe._front_w is not None and moe.shared_experts.down_proj.weight.dtype != moe._front_w.dtype
            ),
        ),
        (TOPK, lambda: route_clauses()[TOPK](moe)),
        (EXPERTS, lambda: route_clauses()[EXPERTS](moe)),
        ("a routed expert norm", lambda: moe.routed_expert_norm is None),
        ("a latent up projection", lambda: moe.routed_expert_up_proj is None),
        (
            "an unquantized latent up projection",
            lambda: (
                moe.routed_expert_up_proj is not None
                and type(moe.routed_expert_up_proj.quant_method).__name__ != "UnquantizedLinearMethod"
            ),
        ),
    )
    unmet = []
    for name, holds in clauses:
        try:
            if holds():
                unmet.append(name)
        except Exception as e:  # a field this SGLang's layer lacks: named, with what was raised
            unmet.append(f"{name} (not readable: {e!r})")
    return unmet


def layer_reasons(i: int, layer) -> list[str]:
    """Why layer i does not run from o_proj on as kimik3_post_attn does."""
    reasons = []
    o_proj = layer.self_attn.o_proj
    hidden = HF_CONFIG["hidden_size"]
    core = HF_CONFIG["num_attention_heads"] * HF_CONFIG["v_head_dim"] // TP_SIZES[0]
    if (
        type(o_proj.quant_method).__name__ != "UnquantizedLinearMethod"
        or o_proj.weight.dtype != torch.bfloat16
        or tuple(o_proj.weight.shape) != (hidden, core)
        or o_proj.bias is not None
        or o_proj.reduce_results
    ):
        reasons.append(
            f"layer {i}: needs o_proj as a bf16 [{hidden}, {core}] linear without bias or its own sum"
        )
    if not layer.use_attn_residuals or not layer._ffn_writes_stream:
        reasons.append(f"layer {i}: needs the attention-residual bank and a latent MoE writing the stream")
    if layer.all_reduce_fusion or layer._sp_moe:
        reasons.append(f"layer {i}: needs the attention's sum on its own, over the whole TP group")
    if unmet := [clause for clause in moe_unmet(layer.mlp) if clause != FRONT_FP32]:
        reasons.append(
            f"layer {i}: needs the MoE as kimik3_post_attn takes it (the fused front, SiTU experts of "
            "MXFP4 weights in aiter's gate-up-interleaved layout: AITER_SITUV2_A8W4=1); it does not hold: "
            + ", ".join(unmet)
        )
    return reasons


def layer_call_args(layer) -> dict:
    """Layer's tensors by kimik3_post_attn's names: SGLang's own, none copied."""
    moe = layer.mlp
    experts, shared = moe.experts, moe.shared_experts
    return {
        "o_weight": layer.self_attn.o_proj.weight,
        "res_proj_weight": layer.mlp_res_proj.weight.view(-1),
        "res_norm_weight": layer.mlp_res_norm.weight,
        "post_norm_weight": layer.post_attention_layernorm.weight,
        "router_weight": moe.gate.weight,
        "correction_bias": moe.gate.e_score_correction_bias,
        "latent_down_weight": moe.routed_expert_down_proj.weight,
        "shared_gate_up_weight": shared.gate_up_proj.weight,
        "shared_down_weight": shared.down_proj.weight,
        "w1": experts.w13_weight,
        "w1_scale": experts.w13_weight_scale,
        "w2": experts.w2_weight,
        "w2_scale": experts.w2_weight_scale,
        "latent_norm_weight": moe.routed_expert_norm.weight,
        "latent_up_weight": moe.routed_expert_up_proj.weight,
        "topk": moe.topk.topk_config.top_k,
        "eps": layer.mlp_res_norm.variance_epsilon,
    }


def front_call_args(layer) -> dict | None:
    """Layer's tensors by kimik3_kda_front's names, SGLang's own, or None for a layer the op does not take: a
    full-attention one, or a KDA one that is not as the op reads it (the in-projection in two weights or SGLang
    1.0.0's zero-padded ``_qkvgbfa_layer`` whose views match them, no convolution bias, the gate's lower bound,
    heads alike, an o_norm weight bf16 holds)."""
    attn = layer.self_attn
    if not hasattr(attn, "qkv_conv1d") or not getattr(attn, "use_full_rank_gate", False):
        return None
    kda, heads, width = attn.attn, attn.A_log.numel(), HF_CONFIG["v_head_dim"]
    if (
        kda.bias is not None
        or kda.lower_bound is None
        or (kda.num_q_heads, kda.num_k_heads, kda.num_v_heads) != (heads, heads, heads)
        or (kda.head_q_dim, kda.head_k_dim, kda.head_v_dim) != (width, width, width)
    ):
        return None
    merged = getattr(attn, "_qkvgbfa_layer", None)
    if merged is not None:
        mw = getattr(merged, "weight", None)
        qkvg_rows = 4 * heads * width
        bfa_rows = (width + heads + 15) // 16 * 16
        expected_sizes = [3 * heads * width, heads * width, width, heads, bfa_rows - width - heads]
        sizes = getattr(attn, "_qkvgbfa_sizes", None)
        if (
            mw is None
            or mw.dtype != torch.bfloat16
            or mw.dim() != 2
            or not mw.is_contiguous()
            or mw.shape[0] != qkvg_rows + bfa_rows
            or sizes is None
            or list(sizes) != expected_sizes
        ):
            return None
        qkvg_w, bfa_w = mw[:qkvg_rows], mw[qkvg_rows:]
    else:
        qkvg, bfa = getattr(attn, "fused_qkvg_proj", None), getattr(attn, "_bfa_w", None)
        if qkvg is None or bfa is None:
            return None
        qkvg_w, bfa_w = qkvg.weight, bfa
    # the op reads o_norm's weight in bf16: 128 values, cast once where the cast keeps them
    onorm = attn.o_norm.weight.to(torch.bfloat16)
    if not torch.equal(onorm.to(attn.o_norm.weight.dtype), attn.o_norm.weight):
        return None
    return {
        "res_proj_weight": layer.self_attention_res_proj.weight.view(-1),
        "res_norm_weight": layer.self_attention_res_norm.weight,
        "in_norm_weight": layer.input_layernorm.weight,
        "qkvg_weight": qkvg_w,
        "bfa_weight": bfa_w,
        "fb_weight": attn.f_b_proj.weight,
        "conv_weight": kda.conv_weights,
        "a_log": attn.A_log.view(-1),
        "dt_bias": attn.dt_bias.view(heads, -1),
        "onorm_weight": onorm,
        "eps": layer.input_layernorm.variance_epsilon,
        "scale": width**-0.5,
        "lower_bound": float(kda.lower_bound),
    }


def _state_cache(backend, layer):
    """The KDA layer's recurrent state as SGLang's KDA backend reads it: through its state pool
    (``state_layer_cache``, SGLang 1.0.0), else through the request pool (0.5.23)."""
    layer_id = layer.self_attn.attn.layer_id
    read = getattr(backend, "state_layer_cache", None)
    return read(layer_id) if read is not None else backend.req_to_token_pool.mamba2_layer_cache(layer_id)


def front_step_reason(layer, forward_batch, rows: int) -> str | None:
    """Why kimik3_kda_front does not take this step, by the checks AKLR's route of SGLang's chain verify makes
    (kda_chain_verify_ring): a verify step of whole chains in ReplaySSM ring mode on the unfused Triton
    kernel's path, without trees, ragged windows, per-step snapshots, a fused accept state or lines picked by
    request (pipeline-stable rows)."""
    from sglang.srt.layers.attention.linear import kda_backend
    from sglang.srt.layers.attention.linear import utils as linear_utils
    from sglang.srt.model_executor.forward_context import get_attn_backend

    spec = forward_batch.spec_info
    steps = getattr(spec, "draft_token_num", None)
    if not steps:
        return "not a verify step"
    backend = get_attn_backend().linear_attn_backend
    metadata, dispatcher = backend.forward_metadata, backend.kernel_dispatcher
    cache = _state_cache(backend, layer)
    # the step's ragged layout: the ForwardBatch's from SGLang 1.0.0 on, its verify input's on 0.5.23
    ragged = (
        forward_batch.ragged_verify_layout
        if hasattr(forward_batch, "ragged_verify_layout")
        else spec.ragged_verify_layout
    )
    checks = (
        (f"{rows} rows in chains of {steps}", rows % steps != 0),
        ("no ReplaySSM ring", getattr(cache, "replayssm_rawv", None) is None),
        ("per-step state snapshots", getattr(cache, "intermediate_ssm", None) is not None),
        ("ragged verify layout", ragged is not None),
        (
            "tree verify",
            metadata.retrieve_next_token is not None
            or metadata.retrieve_next_sibling is not None
            or metadata.retrieve_parent_token is not None,
        ),
        ("fused accept state", getattr(backend, "accept_lens_pool", None) is not None),
        (
            "verify kernel",
            type(dispatcher.verify_kernel).__name__ != "TritonKDAKernel"
            or (dispatcher.verify_backend.is_nv_cutedsl() and kda_backend.is_cuda()),
        ),
        ("pipeline-stable rows", linear_utils.pp_spec_stable_rows_enabled()),
    )
    return ", ".join(name for name, bad in checks if bad) or None


def front_state(layer, requests: int) -> dict:
    """The step's state tensors by kimik3_kda_front's names: this layer's pools and the requests' slots and
    window lines, as SGLang's KDA backend takes them in a verify step in ReplaySSM ring mode."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend().linear_attn_backend
    metadata = backend.forward_metadata
    cache = _state_cache(backend, layer)
    return {
        "conv_state": cache.conv[0],
        "cache_indices": metadata.mamba_cache_indices[:requests],
        "conv_window": cache.intermediate_conv_window[0],
        "window_indices": backend.verify_intermediate_state_indices[:requests],
        "ssm_state": cache.temporal,
        "ring_v": cache.replayssm_rawv,
        "ring_k": cache.replayssm_rawk,
        "ring_g": cache.replayssm_g,
        "ring_beta": cache.replayssm_beta,
    }


def front_stand_in(rows: int, steps: int, n_blocks: int, write_bank: bool, heads: int, device) -> dict:
    """A kimik3_kda_front call's per-step tensors at ``rows // steps`` requests of ``steps`` tokens: pools of two
    slots and lines, all zeros, every request on slot and line 0."""
    hidden, conv = HF_CONFIG["hidden_size"], 3 * heads * HF_CONFIG["v_head_dim"]
    width = HF_CONFIG["v_head_dim"]

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(*shape, dtype=dtype, device=device)

    return {
        "prefix": zeros(rows, hidden),
        "bank": zeros(rows, MAX_BLOCKS, hidden),
        "conv_state": zeros(2, 3, conv),
        "cache_indices": zeros(rows // steps, dtype=torch.int32),
        "conv_window": zeros(2, steps, 3, conv),
        "window_indices": zeros(rows // steps, dtype=torch.int32),
        "ssm_state": zeros(2, heads, width, width, dtype=torch.float32),
        "ring_v": zeros(2, heads, 2 * steps, width),
        "ring_k": zeros(2, heads, 2 * steps, width),
        "ring_g": zeros(2, heads, 2 * steps, width, dtype=torch.float32),
        "ring_beta": zeros(2, heads, 2 * steps, dtype=torch.float32),
        "n_blocks": n_blocks,
        "write_bank": write_bank,
        "core": torch.empty(rows, heads * width, dtype=torch.bfloat16, device=device),
    }


# the fp8 verify kernel's heads at Kimi-K3's 96 heads and 8-token chains: the asm cp round-robin kernel's next count
MLA_KERNEL_HEADS = 128


def mla_call_args(layer, tp_size: int) -> dict | None:
    """Layer's tensors by kimik3_mla_front's names, or None for a layer the op does not take: a KDA one, a DSA one
    (Kimi-K3.1's: the launch computes no indexer), an MLA one whose decode context parallelism does not span the
    ``tp_size`` ranks (the launch packs every rank's heads for the verify, which reads its DCP group's), or one that is
    not as the op reads it (fused_qkv_a, q_b and the output gate in bf16, w_kc, no rotary embedding applied). kc_weight
    is w_kc with its last two dimensions swapped, made once; the rest are SGLang's own."""
    attn = layer.self_attn
    qkv_a, q_b = getattr(attn, "fused_qkv_a_proj_with_mqa", None), getattr(attn, "q_b_proj", None)
    g_proj, w_kc = getattr(attn, "g_proj", None), getattr(attn, "w_kc", None)
    if (
        getattr(attn, "indexer", None) is not None
        or getattr(attn, "dcp_size", 1) != tp_size
        or qkv_a is None
        or q_b is None
        or g_proj is None
        or w_kc is None
        or getattr(attn, "rotary_emb", None) is not None
    ):
        return None
    weights = (qkv_a.weight, q_b.weight, g_proj.weight, w_kc)
    if any(not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 for w in weights):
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
        "eps": layer.input_layernorm.variance_epsilon,
    }


def mla_step_reason(attn, forward_batch) -> str | None:
    """Why kimik3_mla_front does not take this step: not the DCP decode phase with the query replicated on SGLang's
    ROCm MLA path, or a step whose target verify would not read the handed query (``mla_front_verify_reason``)."""
    from sglang.srt.models.deepseek_v2 import AttnForwardMethod

    from aklr.plugins.sglang.models.kimi_k3.api import mla_front_verify_reason

    if not attn.is_dcp_q_replicate_phase(forward_batch) or not attn.is_dcp_mla_decode_phase(forward_batch):
        return "not the DCP decode phase with the query replicated"
    # SGLang's dispatch, which also stamps the attention backend the core reads
    if attn.dispatch_attn_forward_method(forward_batch) != AttnForwardMethod.MLA_ROCM:
        return "not SGLang's ROCm MLA path"
    return mla_front_verify_reason(attn, forward_batch)


def mla_outputs(rows: int, kernel_heads: int, tp_size: int, device) -> dict:
    """A kimik3_mla_front call's outputs at ``rows``, empty."""
    fp8, latent, rope = torch.float8_e4m3fn, HF_CONFIG["kv_lora_rank"], HF_CONFIG["qk_rope_head_dim"]

    def empty(*shape, dtype=fp8):
        return torch.empty(*shape, dtype=dtype, device=device)

    gate = HF_CONFIG["num_attention_heads"] * HF_CONFIG["v_head_dim"] // tp_size
    return {
        "q_packed": empty(rows, kernel_heads, latent + rope),
        "k_nope8": empty(rows, latent),
        "k_pe8": empty(rows, rope),
        "gate": empty(rows, gate, dtype=torch.bfloat16),
    }


def variant(layer) -> tuple[int, bool]:
    """(the bank rows layer's MLP side reads, whether the layer started a block): what its launch is built for."""
    new_block = layer.is_block_write_layer
    return layer.prev_valid_blocks + int(new_block), new_block


def stand_in_call(rows: int, n_blocks: int, new_block: bool, device, tp_size: int) -> dict:
    """A call's per-step tensors at ``rows``, all zeros."""
    hidden = HF_CONFIG["hidden_size"]
    core = HF_CONFIG["num_attention_heads"] * HF_CONFIG["v_head_dim"] // tp_size
    return {
        "core": torch.zeros(rows, core, dtype=torch.bfloat16, device=device),
        "prefix": torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
        "bank": torch.zeros(rows, MAX_BLOCKS, hidden, dtype=torch.bfloat16, device=device),
        "n_blocks": n_blocks,
        "new_block": new_block,
        "tp_size": tp_size,
        "out": torch.empty(rows, hidden, dtype=torch.bfloat16, device=device),
    }


def _op():
    from aklr.plugins.sglang.monokernels.kimik3.api import kimik3_post_attn

    return kimik3_post_attn


def _front_op():
    from aklr.plugins.sglang.monokernels.kimik3.api import kimik3_kda_front

    return kimik3_kda_front


def _mla_op():
    from aklr.plugins.sglang.monokernels.kimik3.api import kimik3_mla_front

    return kimik3_mla_front


def _post_served(covered: dict, widths, tp_size: int) -> tuple[frozenset, dict]:
    """Each ``(rows, n_blocks, new_block)`` at which AKLR serves ``kimik3_post_attn``, and the first
    unserved variant's reason per width."""
    layer = covered[min(covered)]
    args, device = layer_call_args(layer), layer.self_attn.o_proj.weight.device
    served, unserved = set(), {}
    for rows in widths:
        for n_blocks, new_block in sorted({variant(layer) for layer in covered.values()}):
            reason = _op().fallback_reason(
                **stand_in_call(rows, n_blocks, new_block, device, tp_size), **args
            )
            if reason is None:
                served.add((rows, n_blocks, new_block))
            elif rows not in unserved:
                unserved[rows] = (n_blocks, new_block, reason)
    return frozenset(served), unserved


def _front_served(
    fronts: dict, covered: dict, widths, device, steps: int | None = None
) -> tuple[frozenset, int | None]:
    """Each ``(rows, n_blocks, write_bank)`` at which AKLR serves ``kimik3_kda_front``, and the first KDA
    layer index with usable tensors."""
    first = next((i for i in sorted(fronts) if fronts[i] is not None), None)
    if first is None or not widths:
        return frozenset(), None
    per_req = min(widths) if steps is None else steps
    front_args, heads = fronts[first], fronts[first]["a_log"].numel()
    variants = sorted(
        {(layer.prev_valid_blocks, layer.is_block_write_layer) for i, layer in covered.items() if fronts[i]}
    )
    served = set()
    for rows in widths:
        if rows % per_req != 0:
            continue
        for n_blocks, write_bank in variants:
            call = front_stand_in(rows, per_req, n_blocks, write_bank, heads, device) | front_args
            if _front_op().fallback_reason(**call) is None:
                served.add((rows, n_blocks, write_bank))
    return frozenset(served), first


def _mla_served(mlas: dict, covered: dict, widths, tp_size: int, device) -> tuple[frozenset, int | None]:
    """Each ``(rows, n_blocks, write_bank)`` at which AKLR serves ``kimik3_mla_front``, and the first MLA
    layer index with usable tensors."""
    first = next((i for i in sorted(mlas) if mlas[i] is not None), None)
    if first is None:
        return frozenset(), None
    variants = sorted(
        {(layer.prev_valid_blocks, layer.is_block_write_layer) for i, layer in covered.items() if mlas[i]}
    )
    hidden = HF_CONFIG["hidden_size"]
    served = set()
    for rows in widths:
        for n_blocks, write_bank in variants:
            call = {
                "prefix": torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
                "bank": torch.zeros(rows, MAX_BLOCKS, hidden, dtype=torch.bfloat16, device=device),
                "n_blocks": n_blocks,
                "write_bank": write_bank,
                "tp_size": tp_size,
                **mla_outputs(rows, MLA_KERNEL_HEADS, tp_size, device),
                **mlas[first],
            }
            if _mla_op().fallback_reason(**call) is None:
                served.add((rows, n_blocks, write_bank))
    return frozenset(served), first


def variant_point(rows: int, n_blocks: int, new_block: bool, tp_size: int):
    """The Point of a layer variant's kimik3_post_attn call at ``rows`` (the contract's coordinates of
    ``stand_in_call`` on a Kimi-K3 layer's weights): Kimi-K3's sizes on a rank of ``tp_size``, the experts in
    aiter's gate-up-interleaved layout."""
    from aklr.core.contract.spec import PointSpec
    from aklr.plugins.sglang.monokernels.kimik3.contract import KIMIK3_POST_ATTN as contract

    dtypes = {name: "bfloat16" for name in contract.tensors()}
    dtypes |= {"correction_bias": "float32", "w1": "float4_e2m1", "w2": "float4_e2m1"}
    dtypes |= {"w1_scale": "float8_e8m0", "w2_scale": "float8_e8m0"}
    intermediate = HF_CONFIG["moe_intermediate_size"] // tp_size
    return PointSpec(
        contract_id=contract.contract_id,
        axes={
            "n_tokens": rows,
            "model_dim": HF_CONFIG["hidden_size"],
            "o_cols": HF_CONFIG["num_attention_heads"] * HF_CONFIG["v_head_dim"] // tp_size,
            "n_bank_rows": MAX_BLOCKS,
            "latent_dim": HF_CONFIG["routed_expert_hidden_size"],
            "n_routed": HF_CONFIG["num_experts"],
            "inter_dim": intermediate,
            "shared_inter_dim": HF_CONFIG["num_shared_experts"] * intermediate,
        },
        dtypes=dtypes,
        attrs={
            "topk": HF_CONFIG["num_experts_per_token"],
            "tp_size": tp_size,
            "n_blocks": n_blocks,
            "new_block": new_block,
        },
        layout_variant_name="gate_up_interleaved",
    )


def _model_disable_reasons_at(widths: tuple[int, ...]):
    """The spec's check after load, at its widths: the covered layers' layouts, the bank's size, and a width at which
    AKLR serves every layer variant a kernel."""

    def model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
        from sglang.srt.runtime_context import get_parallel

        backbone = model.language_model.model
        covered = _covered(backbone)
        if not covered:
            return ["no layer with a latent MoE"]
        if backbone.attn_bank is None:
            return ["needs the attention-residual bank (attn_res_block_size)"]
        reasons = [r for i, layer in covered.items() for r in layer_reasons(i, layer)]
        deepest = max(variant(layer)[0] for layer in covered.values())
        if deepest > MAX_BLOCKS:
            reasons.append(f"a layer reads {deepest} bank rows, the launch is built for {MAX_BLOCKS}")
        if reasons:
            return reasons
        tp_size = get_parallel().tp_size
        post_ok, unserved = _post_served(covered, widths, tp_size)
        if post_ok:
            return []
        device = covered[min(covered)].self_attn.o_proj.weight.device
        fronts = {i: front_call_args(layer) for i, layer in covered.items()}
        front_ok, _ = _front_served(fronts, covered, widths, device, steps=widths[0] if widths else None)
        mlas = {i: mla_call_args(layer, tp_size) for i, layer in covered.items()}
        mla_ok, _ = _mla_served(mlas, covered, widths, tp_size, device)
        if front_ok or mla_ok:
            return []
        return [
            f"kimik3_post_attn at {rows} rows, {n_blocks} bank rows{' of a starting block' if new_block else ''}: "
            f"no AKLR kernel serves it ({reason.value}; AKLR_MIN_SPEEDUP=0 serves unmeasured kernels)"
            for rows, (n_blocks, new_block, reason) in unserved.items()
        ]

    return model_disable_reasons


class HandOver:
    """A covered layer's o_proj's apply: while ``armed`` (the layer's attention in a routed step) it keeps o_proj's
    input, which the launch takes, and returns ``stand_in`` for its output; else it is o_proj's own."""

    def __init__(self, own, stand_in: dict):
        self.own, self.stand_in = own, stand_in
        self.armed, self.core = False, None

    def quant_method(self):
        """A copy of o_proj's own quant method with this apply, of the same class still: SGLang's DCP decode reads
        the class (_dcp_project_before_merge) to project every head's partial before the exchange."""
        method = copy.copy(self.own)
        method.apply = self.apply
        return method

    def apply(self, layer, x, bias=None):
        if not self.armed:
            return self.own.apply(layer, x, bias=bias)
        self.core = x
        return self.stand_in[x.shape[0]]


class _Layer:
    """A covered layer's ``forward``: in a routed step at a served width, its attention up to o_proj's input
    (``kimik3_kda_front`` where it takes the step, else SGLang's), then ``kimik3_post_attn``; else the layer's
    own."""

    def __init__(
        self, built: _Built, layer, args: dict, hand: HandOver, front: dict | None, mla: dict | None
    ):
        self.built, self.layer, self.args, self.hand, self.front, self.mla = (
            built,
            layer,
            args,
            hand,
            front,
            mla,
        )
        self.own = type(layer).forward.__get__(layer)
        self.n_blocks, self.new_block = variant(layer)
        # whether kimik3_kda_front took the layer's last routed step: said once a change
        self.fronted = None

    def __call__(self, positions, hidden_states, forward_batch, zero_allocator, capture_gathered=None):
        rows = self.built.rows
        if rows is None:
            return self.own(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                capture_gathered=capture_gathered,
            )
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        from aklr.core.runtime.dispatch import FallbackReason

        layer = self.layer
        post_ok = (rows, self.n_blocks, self.new_block) in self.built.post_served
        front_key = (rows, layer.prev_valid_blocks, layer.is_block_write_layer)
        front_ok = self.front is not None and front_key in self.built.front_served
        mla_ok = self.mla is not None and front_key in self.built.mla_served
        if not post_ok:
            if front_ok:
                core = self._front(hidden_states, forward_batch, rows, capture_gathered)
                if core is not None:
                    attn_out = layer.self_attn.o_proj(core)[0]
                    return self._finish_sglang(attn_out, forward_batch)
            if mla_ok:
                attn_out = self._mla(
                    positions,
                    hidden_states,
                    forward_batch,
                    zero_allocator,
                    capture_gathered,
                    rows,
                    hand_over=False,
                )
                if attn_out is not None:
                    return self._finish_sglang(attn_out, forward_batch)
            return self.own(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                capture_gathered=capture_gathered,
            )
        core = self._front(hidden_states, forward_batch, rows, capture_gathered) if front_ok else None
        if core is None and mla_ok:
            core = self._mla(positions, hidden_states, forward_batch, zero_allocator, capture_gathered, rows)
        if core is None:
            core = self._attention(
                positions, hidden_states, forward_batch, zero_allocator, capture_gathered, rows
            )
        bank = self.built.bank.require()
        if bank.num_valid_blocks != self.n_blocks:
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx} reads {bank.num_valid_blocks} bank rows, its launch "
                f"is built for {self.n_blocks}"
            )
        # a layer that started a block has no prefix: its attention's read banked the stream
        prefix = residual_batch.written_residual(forward_batch)
        if (prefix is None) != self.new_block:
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx}'s stream is not as its launch takes it"
            )
        out = _op()(
            core=core.contiguous(),
            prefix=self.hand.stand_in[rows] if prefix is None else prefix,
            bank=bank.block_residual,
            n_blocks=self.n_blocks,
            new_block=self.new_block,
            tp_size=self.built.tp_size,
            out=torch.empty(rows, self.built.hidden, dtype=core.dtype, device=core.device),
            **self.args,
        )
        if isinstance(out, FallbackReason):
            # a captured graph cannot fall back within a step
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx}'s kimik3_post_attn fell back: {out.value}"
            )
        # the launch added the stream in: it is written, not finished through the FFN's boundary
        return residual_batch.set_written(out, forward_batch)

    def _finish_sglang(self, attn_out, forward_batch):
        """Run SGLang's layer tail from attention's o_proj output through the FFN boundary (when a front op
        served this width/variant but ``kimik3_post_attn`` did not)."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        layer = self.layer
        hidden_states = layer.attn_boundary.finish(attn_out, forward_batch)
        if (dwdp := getattr(layer, "_kda_dwdp", None)) is not None:
            dwdp.wait_issued()
        hidden_states = layer.ffn_boundary.prepare(hidden_states, forward_batch)
        if layer._ffn_writes_stream:
            hidden_states = layer.mlp(
                hidden_states, prefix_sum=residual_batch.written_residual(forward_batch)
            )
        elif layer.ffn_boundary.outputs_on_cp_shards(forward_batch):
            hidden_states = layer.mlp(hidden_states, cp_shard_rows=True)
        else:
            hidden_states = layer.mlp(hidden_states)
        return layer.ffn_boundary.finish(hidden_states, forward_batch)

    def _attention(self, positions, hidden_states, forward_batch, zero_allocator, capture_gathered, rows):
        """SGLang's attention up to o_proj's input: its boundary's read, then its attention with o_proj handing
        its input over."""
        layer, hand = self.layer, self.hand
        # the stream entering the layer may still owe a sum (the dense layer's output): the boundary completes it
        x = layer.attn_boundary.prepare(hidden_states, forward_batch, capture_gathered=capture_gathered)
        if x.shape[0] != rows:
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx} has {x.shape[0]} rows in a {rows}-row step"
            )
        hand.armed = True
        try:
            layer._run_self_attn(x, positions, forward_batch, zero_allocator)
        finally:
            hand.armed = False
        core, hand.core = hand.core, None
        if core is None:
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx}'s attention did not reach o_proj"
            )
        return core

    def _front_left(self, reason: str, op: str = "kimik3_kda_front") -> None:
        """The layer's attention left to SGLang this step, said once a change."""
        if self.fronted is not False:
            self.fronted = False
            self.built.say_front(self.layer.layer_idx, reason, op)

    def _mla(
        self, positions, hidden_states, forward_batch, zero_allocator, capture_gathered, rows, hand_over=True
    ):
        """o_proj's input by kimik3_mla_front and SGLang's DCP target verify on its query and gate, or None where
        it does not take the step: a layer it has no tensors for, a stream that still owes a sum, a step that is not
        the DCP decode phase as the op and the verify read it, or a call AKLR does not serve. Every rank decides
        alike: by the layer, the stream's and the step's state and the call's shapes."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
            resolve_attn_backend,
        )

        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.sglang.models.kimi_k3.api import hand_mla_front

        layer, attn, stream = self.layer, self.layer.self_attn, residual_batch.stream_of(forward_batch)
        if (
            self.mla is None
            or capture_gathered is not None
            or not isinstance(hidden_states, torch.Tensor)
            or stream.pending is not None
            or stream.residual is not hidden_states
            or hidden_states.shape[0] != rows
        ):
            return None
        bank = self.built.bank.require()
        if bank.num_valid_blocks != layer.prev_valid_blocks:
            return None
        reason = mla_step_reason(attn, forward_batch)
        if reason is not None:
            return self._front_left(reason, "kimik3_mla_front")
        kernel_heads = resolve_attn_backend(forward_batch).forward_metadata.cprr_kernel_heads
        call = {
            "prefix": hidden_states,
            "bank": bank.block_residual,
            "n_blocks": layer.prev_valid_blocks,
            "write_bank": layer.is_block_write_layer,
            "tp_size": self.built.tp_size,
            **mla_outputs(rows, kernel_heads, self.built.tp_size, hidden_states.device),
            **self.mla,
        }
        reason = _mla_op().fallback_reason(**call)
        if reason is not None:
            return self._front_left(reason.value, "kimik3_mla_front")
        if self.fronted is not True:
            self.fronted = True
            self.built.say_front(layer.layer_idx, None, "kimik3_mla_front")
        out = _mla_op()(**call)
        if isinstance(out, FallbackReason):
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx}'s kimik3_mla_front fell back: {out.value}"
            )
        q_packed, k_nope8, k_pe8, gate = out
        # what the attention boundary's read leaves: the stream written, none where the layer banked it
        if layer.is_block_write_layer:
            bank._count_write(None)
            residual_batch.set_written(None, forward_batch)
        # SGLang's core after its prepare: the KV write's rows, the query (handed, packed) and the gate (handed)
        hand_mla_front(attn, q_packed, gate)
        if not hand_over:
            out = attn.forward_absorb_rocm_core(
                None, k_pe8.unsqueeze(1), None, k_nope8.unsqueeze(1), forward_batch, zero_allocator, positions,
                None, None, None,
            )  # fmt: skip
            return out[0] if isinstance(out, tuple) else out
        hand = self.hand
        hand.armed = True
        try:
            attn.forward_absorb_rocm_core(
                None, k_pe8.unsqueeze(1), None, k_nope8.unsqueeze(1), forward_batch, zero_allocator, positions,
                None, None, None,
            )  # fmt: skip
        finally:
            hand.armed = False
        core, hand.core = hand.core, None
        if core is None:
            raise RuntimeError(f"Kimi-K3 monokernel: layer {layer.layer_idx}'s MLA core did not reach o_proj")
        return core

    def _front(self, hidden_states, forward_batch, rows, capture_gathered):
        """o_proj's input by kimik3_kda_front, or None where it does not take the step: a layer it has no tensors
        for, a stream that still owes a sum (the launch reads a written one), a step that is not a chain verify
        as the op runs it, or a call AKLR does not serve. Every rank decides alike: by the layer, the stream's
        and the step's state and the call's shapes."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        from aklr.core.runtime.dispatch import FallbackReason

        layer, stream = self.layer, residual_batch.stream_of(forward_batch)
        if (
            self.front is None
            or capture_gathered is not None
            or not isinstance(hidden_states, torch.Tensor)
            or stream.pending is not None
            or stream.residual is not hidden_states
            or hidden_states.shape[0] != rows
        ):
            return None
        bank = self.built.bank.require()
        if bank.num_valid_blocks != layer.prev_valid_blocks:
            return None
        reason = front_step_reason(layer, forward_batch, rows)
        if reason is not None:
            return self._front_left(reason)
        call = {
            "prefix": hidden_states,
            "bank": bank.block_residual,
            "n_blocks": layer.prev_valid_blocks,
            "write_bank": layer.is_block_write_layer,
            "core": torch.empty(
                rows, self.built.core, dtype=hidden_states.dtype, device=hidden_states.device
            ),
            **front_state(layer, rows // forward_batch.spec_info.draft_token_num),
            **self.front,
        }
        reason = _front_op().fallback_reason(**call)
        if reason is not None:
            return self._front_left(reason.value)
        if self.fronted is not True:
            self.fronted = True
            self.built.say_front(layer.layer_idx, None)
        core = _front_op()(**call)
        if isinstance(core, FallbackReason):
            raise RuntimeError(
                f"Kimi-K3 monokernel: layer {layer.layer_idx}'s kimik3_kda_front fell back: {core.value}"
            )
        # what the attention boundary's read leaves: the stream written, none where the layer banked it
        if layer.is_block_write_layer:
            bank._count_write(None)
            residual_batch.set_written(None, forward_batch)
        return core


class _Built:
    """The covered layers' wrappers, the widths at which some op of theirs is served (``served``; which op at which
    variant: ``post_served``, ``front_served``, ``mla_served``), and the forward SGLang routes its verify steps to:
    the model's own, inside which the wrapped layers take their launches."""

    def __init__(
        self,
        model,
        served: frozenset,
        tp_size: int,
        post_served: frozenset = frozenset(),
        front_served: frozenset = frozenset(),
        mla_served: frozenset = frozenset(),
    ):
        self.model, self.served, self.tp_size = model, served, tp_size
        self.post_served, self.front_served, self.mla_served = post_served, front_served, mla_served
        self.bank = model.language_model.model.attn_bank
        self.hidden = HF_CONFIG["hidden_size"]
        # o_proj's input on this rank
        self.core = HF_CONFIG["num_attention_heads"] * HF_CONFIG["v_head_dim"] // tp_size
        self._front_said = set()
        # the routed step's rows while it runs, which the wrapped layers read
        self.rows = None

    def say_front(self, layer: int, reason: str | None, op: str = "kimik3_kda_front") -> None:
        """Which layers' attention ``op`` takes, once a (taken or not, why not)."""
        kind = "KDA" if op == "kimik3_kda_front" else "MLA"
        key = (op, reason or "taken")
        if key not in self._front_said:
            self._front_said.add(key)
            _LOGGER.warning(
                "Kimi-K3 monokernel: %s %s (first at layer %d)",
                op,
                f"takes {kind} layers' attention"
                if reason is None
                else f"leaves an {kind} layer to SGLang: {reason}",
                layer,
            )

    def forward(self, plan, *args, **kwargs):
        """The model's own ``forward`` (Kimi-K3's or Kimi-K3.1's) for a routed verify step."""
        rows = plan.key.rows
        self.rows = rows if rows in self.served else None
        try:
            return type(self.model).forward(self.model, *args, **kwargs)
        finally:
            self.rows = None


def _gather_tp(obj):
    """``obj`` from every rank of the TP group, in rank order."""
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    out = [None] * group.world_size
    dist.all_gather_object(out, obj, group=group.cpu_group)
    return out


def _by_rank(failures: list[dict], name: str) -> str:
    """What each rank that failed ``name`` said, or "" where none did."""
    return "; ".join(f"rank {rank}: {failed[name]}" for rank, failed in enumerate(failures) if name in failed)


def prepare_everywhere(launches: dict, device, tp_size: int, gather) -> dict[str, str]:
    """Each op's launches, as ``{name: (op, calls)}``, made ready on every rank before any of them runs: every kernel
    compiled and this rank's buffers built (the kernel module's ``prepare``, which calls on no other rank; a module
    without one is left to its first launch), then the buffers connected across the ranks (its ``connect``). An op
    some rank cannot prepare or connect is declined by all of them, so no rank is left inside a launch its peers never
    make. Returns why each declined op was. Collective: every rank calls it with the same names, through ``gather``."""
    failed, offers = {}, {}
    for name, (op, calls) in launches.items():
        offers[name] = {}
        try:
            for call in calls():
                module = sys.modules[op.serving(**call).misc["module_name"]]
                # a module without one builds as it is first launched
                if prepare := getattr(module, "prepare", None):
                    offers[name][module.__name__] = prepare(**call)
        except Exception as e:  # raised here, it would leave the other ranks in the gather
            failed[name] = repr(e)
    every = gather((failed, offers))
    declined = {name: why for name in launches if (why := _by_rank([f for f, _ in every], name))}
    failed = {}
    for name in launches:
        if name in declined:
            continue
        try:
            for module in every[0][1][name]:
                sys.modules[module].connect(device, tp_size, [theirs[name][module] for _, theirs in every])
        except Exception as e:  # likewise
            failed[name] = repr(e)
    connected = gather(failed)
    return declined | {name: why for name in launches if (why := _by_rank(connected, name))}


def _build(model, hf_config, ctx, steps: int | None = None) -> _Built:
    """Each covered layer's forward wrapped and its o_proj handing over; every launch AKLR serves, at each routed
    width and layer variant, made ready on every rank (``prepare_everywhere``) and then run once, outside the
    capture."""
    from sglang.srt.runtime_context import get_parallel

    backbone, tp_size = model.language_model.model, get_parallel().tp_size
    covered = _covered(backbone)
    first = covered[min(covered)]
    args, device = layer_call_args(first), first.self_attn.o_proj.weight.device
    op = _op()
    post_served, unserved = _post_served(covered, ctx.widths, tp_size)
    # a width the fronts serve is built without them: say which layer variants end in SGLang's tail there, and why
    variants = len({variant(layer) for layer in covered.values()})
    for rows, (n_blocks, new_block, reason) in sorted(unserved.items()):
        _LOGGER.warning(
            "Kimi-K3 monokernel: kimik3_post_attn does not serve %d of %d layer variants at %d rows (first: %d bank "
            "rows%s: %s); those layers end their %d-row steps in SGLang's tail",
            variants - sum(served_rows == rows for served_rows, _, _ in post_served),
            variants,
            rows,
            n_blocks,
            " of a starting block" if new_block else "",
            reason.value,
            rows,
        )
    # kimik3_kda_front likewise, on stand-in pools: per-request verify chains of ``per_req`` tokens
    per_req = min(ctx.widths) if steps is None else steps
    fronts = {i: front_call_args(layer) for i, layer in covered.items()}
    front_served, first_front = _front_served(fronts, covered, ctx.widths, device, steps=per_req)
    # kimik3_mla_front likewise, on stand-in rows
    mlas = {i: mla_call_args(layer, tp_size) for i, layer in covered.items()}
    mla_served, first_mla = _mla_served(mlas, covered, ctx.widths, tp_size, device)

    def post_calls():
        for rows, n_blocks, new_block in sorted(post_served):
            yield stand_in_call(rows, n_blocks, new_block, device, tp_size) | args

    def front_calls():
        if first_front is None:
            return
        front_args, heads = fronts[first_front], fronts[first_front]["a_log"].numel()
        for rows, n_blocks, write_bank in sorted(front_served):
            yield front_stand_in(rows, per_req, n_blocks, write_bank, heads, device) | front_args

    def mla_calls():
        hidden = HF_CONFIG["hidden_size"]
        for rows, n_blocks, write_bank in sorted(mla_served):
            yield {
                "prefix": torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
                "bank": torch.zeros(rows, MAX_BLOCKS, hidden, dtype=torch.bfloat16, device=device),
                "n_blocks": n_blocks,
                "write_bank": write_bank,
                "tp_size": tp_size,
                **mla_outputs(rows, MLA_KERNEL_HEADS, tp_size, device),
                **mlas[first_mla],
            }

    launches = {
        "kimik3_post_attn": (op, post_calls),
        "kimik3_kda_front": (_front_op(), front_calls),
        "kimik3_mla_front": (_mla_op(), mla_calls),
    }
    declined = prepare_everywhere(launches, device, tp_size, _gather_tp)
    for name, why in declined.items():
        _LOGGER.warning("Kimi-K3 monokernel: %s is left to SGLang on every rank: %s", name, why)
    # an op declined here has no launch left below, on this rank or any other
    post_served = frozenset() if "kimik3_post_attn" in declined else post_served
    front_served = frozenset() if "kimik3_kda_front" in declined else front_served
    mla_served = frozenset() if "kimik3_mla_front" in declined else mla_served
    # each launch once, in the same order on every rank (kimik3_mla_front is collective: every rank's launch takes
    # the others' heads)
    for name, (launch, calls) in launches.items():
        if name not in declined:
            for call in calls():
                launch(**call)
    served = frozenset(rows for rows, _, _ in post_served | front_served | mla_served)
    built = _Built(
        model, served, tp_size, post_served=post_served, front_served=front_served, mla_served=mla_served
    )
    # o_proj's stand-in output, and the unread prefix of a layer that started a block: one a width
    stand_in = {
        rows: torch.zeros(rows, HF_CONFIG["hidden_size"], dtype=torch.bfloat16, device=device)
        for rows in served
    }
    for layer in covered.values():
        hand = HandOver(layer.self_attn.o_proj.quant_method, stand_in)
        layer.self_attn.o_proj.quant_method = hand.quant_method()
        layer.forward = _Layer(
            built, layer, layer_call_args(layer), hand, fronts[layer.layer_idx], mlas[layer.layer_idx]
        )
    torch.cuda.synchronize()
    return built


def _build_for(steps: int):
    def build(model, hf_config, ctx) -> _Built:
        return _build(model, hf_config, ctx, steps=steps)

    return build


def _spec(
    name: str, widths: tuple[int, ...], algorithm: str, attention: str, features: frozenset
) -> MonoSpec:
    """A spec of these launches: routed steps of ``widths`` rows, each the verify of ``algorithm``'s draft chains, on
    the ``attention`` decode backend (the full-attention layers' own; the KDA layers' is SGLang's linear one)."""
    return MonoSpec(
        name=name,
        devices={"gfx950": DeviceLimits(widths=widths, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
        # verify steps; decode context parallelism, which ends inside the attention the launch starts after
        features=frozenset({Feature.SPECULATIVE_DECODING, Feature.CONTEXT_PARALLEL}) | features,
        requires=Requirements(
            dtypes=frozenset({"bfloat16"}),
            attention_backends=frozenset({attention}),
            server_args={
                # a routed step is the verify of a request's draft chain
                "speculative_algorithm": frozenset({algorithm}),
                # the launches record no expert distribution
                "expert_distribution_recorder_mode": frozenset({None}),
                # the launches read the router's ids as the experts' rows: no logical-to-physical map
                "init_expert_location": frozenset({"trivial"}),
                "enable_eplb": frozenset({False}),
                "ep_num_redundant_experts": frozenset({0}),
            },
            env={
                # the launches route with the model's own router
                "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
                "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
            },
        ),
        numerics=NUMERICS,
        model_disable_reasons=_model_disable_reasons_at(widths),
        build=_build_for(widths[0]),
        api_version=1,  # SGLang's MONOKERNEL_API_VERSION
        config_disable_reasons=config_disable_reasons,
    )


SPEC = _spec("kimik3_aklr", ROWS, "DSPARK", "aiter", frozenset())
# Kimi-K3.1: SGLang serves its DSA layers on the dsa backend, which it picks for every model with DSA layers (aiter's
# has no indexer); those layers' attention is SGLang's in a routed step too. Its daily recipe offloads KV to the
# host (--enable-hierarchical-cache): steps the launches take read the device's pools alone
SPEC_K31 = _spec("kimik31_aklr", ROWS_K31, "DFLASH", "dsa", frozenset({Feature.KV_OFFLOAD}))
