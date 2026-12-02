# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark (Quark MXFP4)'s monokernel spec (RFC sgl-project/sglang#43949). In a routed DFlash verify step
(8 rows a request), each decoder layer with MXFP4 experts is one launch of ``muse_spark_layer``: the layer from
its projected queries on, and the next layer's projection and cache write. The first launch's projection, the
layers with bf16 experts (the first and the last) and every other step run SGLang's code."""

from __future__ import annotations

import importlib.util
import math

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from aklr.plugins.sglang.monokernels.muse_spark_layer import DRAFT_TOKENS, HF_CONFIG, TP

# the rows a routed step may have: the op's workloads (1 and 2 requests); SGLang's forward runs the others
ROWS = (8, 16)
# one workgroup a CU on MI355X
RESIDENT_BLOCKS = 256
# a rank's query and KV heads, 64 values each
HEADS = HF_CONFIG["num_attention_heads"] // TP
KV_HEADS = HF_CONFIG["num_key_value_heads"] // TP
HEAD_DIM = HF_CONFIG["head_dim"]
HIDDEN = HF_CONFIG["hidden_size"]
EXPERTS = HF_CONFIG["num_local_experts"]
POOLED = HF_CONFIG["moe_hidden_size"]
INTER = HF_CONFIG["moe_intermediate_size"]
# a sliding layer attends the keys fewer than this many positions before the row
WINDOW = HF_CONFIG["sliding_window"] - 1
PAGE = 16
# the experts the op takes: Quark's stored MXFP4 layout
MXFP4_EXPERTS = "MuseSpark1xMxfp4Experts"
# the stand-in caches' rows: a page
_STAND_IN_SLOTS = PAGE

# SGLang reads the kind alone, and wants a bound with it. The contract bounds the launch against its reference
# at 18 dB; a launch and SGLang's own layer, both within that, are this close
NUMERICS = Numerics(NumericsKind.TOLERANCE, {"layer.next_input.cosine": 0.99})


def _text(hf_config):
    # the released checkpoint nests the text model's config
    return getattr(hf_config, "text_config", None) or hf_config


def _same(got, want) -> bool:
    if isinstance(want, float):
        return got is not None and math.isclose(float(got), want, rel_tol=1e-6)
    return got == want


def config_disable_reasons(cfg, hf_config) -> list[str]:
    """Before load: the checks ``Requirements`` cannot state."""
    text = _text(hf_config)
    reasons = [
        f"needs Muse Spark's {key} = {want!r}, got {getattr(text, key, None)!r}"
        for key, want in HF_CONFIG.items()
        if not _same(getattr(text, key, None), want)
    ]
    kinds = set(getattr(text, "mlp_layer_types", None) or ())
    if kinds != {"sparse"}:
        reasons.append(f"needs routed experts in every layer, got mlp_layer_types {sorted(kinds)}")
    kinds = set(getattr(text, "layer_types", None) or ())
    if not kinds <= {"sliding_attention", "full_attention"}:
        reasons.append(f"needs sliding or full attention layers, got layer_types {sorted(kinds)}")
    # the op is a verify step's layer: 8 rows a request
    if cfg.speculative_num_draft_tokens != DRAFT_TOKENS:
        reasons.append(f"needs {DRAFT_TOKENS} draft tokens, got {cfg.speculative_num_draft_tokens}")
    reasons += [
        f"needs {package}" for package in ("flydsl", "mori") if importlib.util.find_spec(package) is None
    ]
    return reasons


def covered(layers) -> tuple[int, ...]:
    """The layers a launch replaces: those with MXFP4 experts and a layer after them, whose projection the
    launch runs too."""
    return tuple(
        i for i, layer in enumerate(layers[:-1]) if type(layer.mlp.experts).__name__ == MXFP4_EXPERTS
    )


def _norm_reasons(norm, what: str, eps: float, weighted: bool) -> list[str]:
    if not _same(norm.eps, eps) or bool(norm.has_weight) != weighted:
        gain = "a gain" if weighted else "no gain"
        return [f"{what}: needs eps {eps} and {gain}, got eps {norm.eps} and has_weight {norm.has_weight}"]
    return []


def _gate_reasons(gate, what: str) -> list[str]:
    width = None if gate.gate is None else gate.gate.numel()
    want = HF_CONFIG["residual_gate_temperature"]
    if width != HIDDEN or not _same(gate.temperature, want):
        return [f"{what}: needs a gate a channel at temperature {want}, got {width} at {gate.temperature}"]
    return []


def layer_reasons(i: int, layer, next_layer, rank: int) -> list[str]:
    """Why layer i's constants are not the ones the kernel builds in (the op's contract checks each tensor's
    shape, dtype and layout)."""
    attn, moe, eps, post_eps = (
        layer.self_attn,
        layer.mlp,
        HF_CONFIG["rms_norm_eps"],
        HF_CONFIG["post_norm_eps"],
    )
    reasons = []
    if not (attn.use_qk_norm and attn.use_o_gate and attn.use_o_norm):
        reasons.append(f"layer {i}: needs the q and k norms, the output norm and the output gate")
    constants = (
        ("softmax scale", attn.scaling, HEAD_DIM**-0.5),
        ("query scale", attn.scale_query_by, HF_CONFIG["qk_scale_factor"]),
        ("q, k and o norm eps", attn.norm_eps, eps),
        ("top-k", moe.top_k, HF_CONFIG["num_experts_per_tok"]),
        ("route scale", moe.route_scale, HF_CONFIG["routed_scaling_factor"]),
        ("route eps", moe.route_eps, 1e-15),
        ("router multiplier", moe.router_multiplier, HF_CONFIG["output_multiplier"]),
        ("first local expert", moe.local_expert_start, rank * (EXPERTS // TP)),
    )
    reasons += [
        f"layer {i}: needs {what} {want}, got {got}" for what, got, want in constants if not _same(got, want)
    ]
    for owner in (attn, next_layer.self_attn):
        rope, window = owner.rotary_emb, owner.attn.sliding_window_size
        if rope is not None and (rope.is_neox_style or rope.rotary_dim != HEAD_DIM):
            reasons.append(f"layer {i}: needs an interleaved rotary over the {HEAD_DIM} values of a head")
        if window not in (WINDOW, -1):
            reasons.append(f"layer {i}: needs full attention or a window of {WINDOW}, got {window}")
        if owner.attn.k_scale is not None or owner.attn.v_scale is not None:
            reasons.append(f"layer {i}: needs no K or V scale a layer")
    norms = (
        (layer.post_attn_norm, "post_attn_norm", post_eps, False),
        (layer.pre_feedforward_layernorm, "pre_feedforward_layernorm", eps, True),
        (moe.pre_expert_norm, "pre_expert_norm", eps, True),
        (moe.post_expert_norm, "post_expert_norm", post_eps, True),
        (layer.post_feedforward_layernorm, "post_feedforward_layernorm", post_eps, True),
        (next_layer.self_attn.pre_attn_norm, "the next pre_attn_norm", eps, True),
    )
    for norm, what, norm_eps, weighted in norms:
        reasons += _norm_reasons(norm, f"layer {i} {what}", norm_eps, weighted)
    for gate in ("post_attention_residual_gate", "post_feedforward_residual_gate"):
        reasons += _gate_reasons(getattr(layer, gate), f"layer {i} {gate}")
    return reasons


def _norm_weight(norm) -> torch.Tensor:
    """A norm's gain as the kernel reads it, ``weight + gain_center`` in bf16: SGLang's cache of it, else a copy."""
    cached = getattr(norm, "_effective_weight_cache", None)
    if cached is not None:
        return cached.data
    with torch.no_grad():
        return norm._get_effective_weight().detach().to(torch.bfloat16).contiguous()


def _gate_coefficients(gate) -> tuple[torch.Tensor, torch.Tensor]:
    """A residual gate's (alpha, beta), f32 a channel: SGLang's precomputed ones, else computed as it does."""
    alpha, beta = gate._alpha, gate._beta
    if alpha is None or beta is None:
        with torch.no_grad():
            alpha, beta = gate._coefficients(gate.gate.view(1, -1).float() / gate.temperature)
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.full_like(beta, float(alpha))
    return alpha.reshape(-1).float().contiguous(), beta.reshape(-1).float().contiguous()


def _router(moe) -> tuple[torch.Tensor, torch.Tensor]:
    """The f32 router as its bf16 high part and remainder, a row an expert."""
    with torch.no_grad():
        weight = moe.router.weight.data.T
        hi = weight.to(torch.bfloat16).contiguous()
        return hi, (weight - hi.float()).to(torch.bfloat16).contiguous()


def layer_call_args(layer, next_layer, rotary) -> dict:
    """Layer's tensors and scalars by the op's names, the experts (``expert_slices``) and the step's tensors
    aside. ``rotary`` stands in where the next layer rotates nothing."""
    attn, moe, next_attn = layer.self_attn, layer.mlp, next_layer.self_attn
    alpha, beta = _gate_coefficients(layer.post_attention_residual_gate)
    alpha2, beta2 = _gate_coefficients(layer.post_feedforward_residual_gate)
    router_hi, router_lo = _router(moe)
    next_rope = next_attn.rotary_emb is not None
    return {
        "o_proj": attn.o_proj.weight.data,
        "alpha": alpha,
        "beta": beta,
        "pre_norm_weight": _norm_weight(layer.pre_feedforward_layernorm),
        "router_hi": router_hi,
        "router_lo": router_lo,
        "router_bias": moe.expert_bias.data,
        "pooler": moe.pre_expert_proj.weight.data,
        "pooled_norm_weight": _norm_weight(moe.pre_expert_norm),
        "expert_norm_weight": _norm_weight(moe.post_expert_norm),
        "unpooler": moe.post_expert_proj.weight.data,
        "post_ffn_weight": _norm_weight(layer.post_feedforward_layernorm),
        "alpha2": alpha2,
        "beta2": beta2,
        "next_norm_weight": _norm_weight(next_attn.pre_attn_norm),
        "next_qkvg": next_attn.qkv_proj.weight.data,
        "rotary": next_attn.rotary_emb.cos_sin_cache.data if next_rope else rotary,
        "scale": float(attn.scaling),
        "sliding_window": WINDOW if attn.attn.sliding_window_size == WINDOW else 0,
        "next_rope": next_rope,
        "next_sliding": next_attn.attn.sliding_window_size == WINDOW,
        "tp_size": TP,
    }


def _any_rotary(layers) -> torch.Tensor | None:
    tables = (layer.self_attn.rotary_emb for layer in layers)
    return next((rope.cos_sin_cache.data for rope in tables if rope is not None), None)


def expert_slices(experts: dict, rank: int, group) -> dict:
    """Each layer's experts as the op takes them: this rank's rows of every expert (a TP share of the gate and up
    rows and of the down rows, with their scales), in expert order. EP holds whole experts a rank, so the rows
    come from every rank: an all-to-all a tensor over ``group``, which every rank runs."""
    import torch.distributed as dist

    def exchange(parts):
        sent = torch.stack(parts).contiguous()
        got = torch.empty_like(sent)
        dist.all_to_all_single(got, sent, group=group)
        return got

    up, down, out = INTER // TP, POOLED // TP, {}
    with torch.no_grad():
        for i, e in experts.items():

            def gate_up(t, r):
                return torch.cat(
                    [t[:, r * up : (r + 1) * up], t[:, INTER + r * up : INTER + (r + 1) * up]], 1
                )

            def of(t, rows):
                return exchange([rows(t, r) for r in range(TP)]).reshape(EXPERTS, -1, t.shape[-1])

            out[i] = {
                "w13": of(e.w13_weight.data, gate_up),
                "w13_scale": of(e.w13_weight_scale.data, gate_up),
                "w2": of(e.w2_weight.data, lambda t, r: t[:, r * down : (r + 1) * down]),
                "w2_scale": of(e.w2_weight_scale.data, lambda t, r: t[:, r * down : (r + 1) * down]),
            }
    return out


def _empty(shape, dtype, device) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device=device)


class _Step:
    """A width's buffers: the queries and output gates the launches hand on, their outputs, and the step's
    lengths, positions and slots in the op's dtypes."""

    def __init__(self, rows: int, device):
        self.q = _empty((rows, HEADS, HEAD_DIM), torch.bfloat16, device)
        self.o_gate = torch.empty_like(self.q)
        self.next_input = _empty((rows, HIDDEN), torch.bfloat16, device)
        self.next_k = _empty((rows, KV_HEADS, HEAD_DIM), torch.bfloat16, device)
        self.next_v = torch.empty_like(self.next_k)
        self.context_lens = _empty((rows // DRAFT_TOKENS,), torch.int32, device)
        self.positions = _empty((rows,), torch.int64, device)
        self.slots = _empty((rows,), torch.int64, device)


def stand_in_call(rows: int, device) -> dict:
    """A call's per-step tensors and experts at ``rows``: caches of its own, a page each, and experts of no
    value. For asking whether AKLR serves the width, not for running."""
    step, fp8, u8 = _Step(rows, device), torch.float8_e4m3fn, torch.uint8

    def cache():
        return torch.zeros(_STAND_IN_SLOTS, KV_HEADS, HEAD_DIM, dtype=fp8, device=device)

    return {
        "q": step.q,
        "o_gate": step.o_gate,
        "residual": _empty((rows, HIDDEN), torch.float32, device),
        "k_cache": cache(),
        "v_cache": cache(),
        "page_table": torch.zeros(rows // DRAFT_TOKENS, 1, dtype=torch.int32, device=device),
        "context_lens": step.context_lens,
        "w13": _empty((EXPERTS, 2 * INTER // TP, POOLED // 2), u8, device),
        "w13_scale": _empty((EXPERTS, 2 * INTER // TP, POOLED // 32), u8, device),
        "w2": _empty((EXPERTS, POOLED // TP, INTER // 2), u8, device),
        "w2_scale": _empty((EXPERTS, POOLED // TP, INTER // 32), u8, device),
        "positions": step.positions,
        "slots": step.slots,
        "swa_map": torch.arange(_STAND_IN_SLOTS, dtype=torch.int64, device=device),
        "next_k_cache": cache(),
        "next_v_cache": cache(),
        "next_input": step.next_input,
        "next_k": step.next_k,
        "next_v": step.next_v,
    }


def _op():
    from aklr.plugins.sglang.monokernels.muse_spark_layer.api import muse_spark_layer

    return muse_spark_layer


def unserved(args: dict, widths, device) -> dict:
    """Each width at which AKLR serves a layer of ``args`` no kernel, with its FallbackReason."""
    reasons = {}
    for rows in widths:
        reason = _op().fallback_reason(**stand_in_call(rows, device), **args)
        if reason is not None:
            reasons[rows] = reason
    return reasons


def _language_model(model):
    return model.model.language_model


def _first_args(lm) -> dict:
    first = covered(lm.layers)[0]
    return layer_call_args(lm.layers[first], lm.layers[first + 1], _any_rotary(lm.layers))


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    """After load: the model's kind and parallelism, the covered layers' constants, and a served kernel at some
    width."""
    from sglang.srt.rocm_muse_spark.model import MuseSpark1xModel
    from sglang.srt.runtime_context import get_parallel

    lm = _language_model(model)
    if not isinstance(lm, MuseSpark1xModel):
        return [f"needs SGLang's ROCm Muse Spark model, got {type(lm).__name__}"]
    reasons, p = [], get_parallel()
    if lm._ffn_boundaries is None:
        reasons.append("needs the fused FFN boundary (MUSE_FUSE_FFN_BOUNDARY), which the launches hand on")
    if lm.residual_dtype != torch.float32:
        reasons.append(f"needs an f32 residual stream, got {lm.residual_dtype}")
    if model.nvfp4_checkpoint:
        reasons.append("needs Quark MXFP4 experts, got NVFP4")
    if (p.attn_tp_size, p.moe_tp_size, p.moe_ep_size) != (TP, 1, TP):
        reasons.append(
            f"needs attention TP {TP} and expert EP {TP}, got attention TP {p.attn_tp_size}, MoE TP "
            f"{p.moe_tp_size} and EP {p.moe_ep_size}"
        )
    layers = lm.layers
    if not covered(layers):
        reasons.append("no layer with MXFP4 experts in Quark's stored layout")
    if _any_rotary(layers) is None:
        reasons.append("no layer with a rotary table")
    if reasons:
        return reasons
    reasons = [r for i in covered(layers) for r in layer_reasons(i, layers[i], layers[i + 1], p.tp_rank)]
    if reasons:
        return reasons
    without = unserved(_first_args(lm), ROWS, lm.norm.weight.device)
    if len(without) < len(ROWS):
        return []
    return [
        f"muse_spark_layer at {rows} rows: no AKLR kernel serves it ({reason.value}; AKLR_MIN_SPEEDUP=0 serves "
        "unmeasured kernels)"
        for rows, reason in without.items()
    ]


def cache_reasons(backend, pool, layers) -> list[str]:
    """Why the launches cannot read and write this backend's caches: SGLang sizes them after the build."""
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

    if not isinstance(backend, AiterAttnBackend) or not backend.use_triton_unified_attention:
        return [f"needs aiter's unified attention backend, got {type(backend).__name__}"]
    if not backend.use_sliding_window_kv_pool or type(pool).__name__ != "SWAKVPool":
        return [f"needs the sliding-window KV pool, got {type(pool).__name__}"]
    reasons = []
    if backend.page_size != PAGE or backend.kv_cache_dtype != torch.float8_e4m3fn:
        reasons.append(f"needs an E4M3 cache of {PAGE} keys a page")
    swa_map = pool.full_to_swa_index_mapping
    if swa_map is None or swa_map.dtype != torch.int64 or not swa_map.is_contiguous():
        reasons.append("needs the sliding pool's slot table contiguous in int64")
    for name in ("k_scale", "v_scale"):
        scale = getattr(backend, name, None)
        if scale is not None and (scale.numel() != 1 or float(scale) != 1.0):
            reasons.append(f"needs {name} 1, got {scale}: the launches write E4M3 unscaled")
    for i, layer in enumerate(layers):
        attn = layer.self_attn.attn
        _, is_sliding = pool.layers_mapping[attn.layer_id]
        if is_sliding != (attn.sliding_window_size == WINDOW):
            reasons.append(
                f"layer {i}: its cache is in the other pool than its window {attn.sliding_window_size}"
            )
    return reasons


class _Built:
    """The covered layers' tensors, the widths AKLR serves the launch at, and the forward SGLang routes its verify
    steps to."""

    def __init__(self, lm, layers: dict, served: frozenset, original):
        self.lm, self.model, self.layers, self.served = lm, _language_model(lm), layers, served
        # the model class's own forward: a width AKLR does not serve, or a batch with media
        self.original = original
        device = self.model.norm.weight.device
        self.steps = {rows: _Step(rows, device) for rows in served}
        # bound at the first routed forward
        self.caches = self.swa_map = None

    def forward(self, plan, input_ids, positions, forward_batch, input_embeds=None, *args, **kwargs):
        """``MuseSparkForConditionalGeneration.forward`` for a routed verify step."""
        lm = self.lm
        if plan.key.rows not in self.served or (
            input_ids is not None
            and not forward_batch.forward_mode.is_decode()
            and forward_batch.contains_mm_inputs()
        ):
            # the model's forward embeds the media, then comes back with the embeddings
            return self.original(input_ids, positions, forward_batch, input_embeds=input_embeds)
        if input_embeds is None:
            input_embeds = lm.get_input_embeddings()(input_ids)
        hidden, aux = self._model(plan.key.rows, positions, forward_batch, input_embeds)
        return lm.logits_processor(input_ids, hidden, lm.lm_head, forward_batch, aux)

    def _model(self, rows: int, positions, forward_batch, input_embeds):
        """``MuseSpark1xModel.forward`` on a verify step without sequence parallelism, a covered layer its
        launch: (the final norm's output, the DFlash draft's hidden states)."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        m, step = self.model, self.steps[rows]
        if self.caches is None:
            self._bind()
        metadata = get_attn_backend().forward_metadata
        step.context_lens.copy_(forward_batch.seq_lens[: rows // DRAFT_TOKENS])
        step.positions.copy_(positions)
        step.slots.copy_(forward_batch.out_cache_loc[:rows])
        stream = input_embeds.to(m.residual_dtype).contiguous()
        attn_input = m.layers[0].self_attn_input_norm(stream).contiguous()
        aux, last, projected = [], len(m.layers) - 1, False
        for i, layer in enumerate(m.layers):
            if i not in self.layers:
                out = layer(
                    positions,
                    stream,
                    forward_batch,
                    attn_input=attn_input,
                    ffn_boundary=m._ffn_boundaries[i],
                    pre_norm_dtype=torch.bfloat16 if i == last else None,
                )
                stream, attn_input, projected = out[0].contiguous(), out[1], False
            else:
                if not projected:
                    self._project(i, layer, positions, attn_input, forward_batch, step)
                attn_input, projected = self._launch(i, stream, metadata, step), True
            if i in m.layers_to_capture:  # set after attach: read every step
                aux.append(stream.to(torch.bfloat16))
        return attn_input, (aux if self.lm.capture_aux_hidden_states else None)

    def _project(self, i: int, layer, positions, attn_input, forward_batch, step) -> None:
        """Layer i's queries and output gate into ``step``, its keys and values into its caches, by SGLang's
        fused projection: the launch before a covered layer runs them, and this layer has none."""
        from sglang.srt.rocm_muse_spark.attention_kv_write import qkv_proj_norm_rope_kv_write

        projected = qkv_proj_norm_rope_kv_write(layer.self_attn, positions, attn_input, forward_batch)
        if projected is None:
            raise RuntimeError(f"Muse Spark monokernel: SGLang's fused projection does not run layer {i}")
        q, _, _, o_gate = projected
        step.q.copy_(q.reshape(step.q.shape))
        step.o_gate.copy_(o_gate.reshape(step.o_gate.shape))

    def _launch(self, i: int, stream, metadata, step) -> torch.Tensor:
        """Layer i's launch: the residual stream updated in place, the next layer's queries and output gate left
        in ``step``; returns the next layer's input."""
        from aklr.core.runtime.dispatch import FallbackReason

        (k_cache, v_cache, is_sliding), (next_k_cache, next_v_cache, _) = self.caches[i], self.caches[i + 1]
        out = _op()(
            q=step.q,
            o_gate=step.o_gate,
            residual=stream,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.swa_page_table if is_sliding else metadata.kv_indices,
            context_lens=step.context_lens,
            positions=step.positions,
            slots=step.slots,
            swa_map=self.swa_map,
            next_k_cache=next_k_cache,
            next_v_cache=next_v_cache,
            next_input=step.next_input,
            next_k=step.next_k,
            next_v=step.next_v,
            **self.layers[i],
        )
        if isinstance(out, FallbackReason):
            raise RuntimeError(f"Muse Spark monokernel: layer {i}'s muse_spark_layer fell back: {out.value}")
        return step.next_input

    def _bind(self) -> None:
        """At the first routed forward, which every rank runs outside a capture: the caches SGLang sized after
        the build, checked on every rank, and the experts' rows a rank (0.8 GB a layer) from the memory SGLang
        leaves outside its static fraction."""
        import torch.distributed as dist
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.runtime_context import get_parallel

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Muse Spark monokernel: the first routed forward is inside a graph capture")
        backend, p, layers = get_attn_backend(), get_parallel(), self.model.layers
        pool = backend.token_to_kv_pool
        every = [None] * p.tp_group.world_size
        # the ranks stop together: one raising alone would leave the others waiting in the exchange below
        dist.all_gather_object(every, cache_reasons(backend, pool, layers), group=p.tp_group.cpu_group)
        if reasons := [f"rank {rank}: {why}" for rank, whys in enumerate(every) for why in whys]:
            raise ValueError("Muse Spark monokernel: " + "; ".join(reasons))
        experts = {i: layers[i].mlp.experts for i in self.layers}
        for i, slices in expert_slices(experts, p.tp_rank, p.tp_group.device_group).items():
            self.layers[i] |= slices
        self.swa_map = pool.full_to_swa_index_mapping
        self.caches = [
            (
                *pool.get_kv_buffer(layer.self_attn.attn.layer_id),
                pool.layers_mapping[layer.self_attn.attn.layer_id][1],
            )
            for layer in layers
        ]


def join_mori(group) -> None:
    """mori's symmetric heap over the TP group, which the kernel's ranks push their partial rows through: every
    rank joins it once, before its first launch."""
    import mori.shmem

    torch._C._distributed_c10d._register_process_group("mori", group)
    mori.shmem.shmem_torch_process_group_init("mori")


def _build(model, hf_config, ctx) -> _Built:
    """The covered layers' tensors, and the routed widths AKLR serves the launch at."""
    from sglang.srt.runtime_context import get_parallel

    lm = _language_model(model)
    layers, rotary = lm.layers, _any_rotary(lm.layers)
    args = {i: layer_call_args(layers[i], layers[i + 1], rotary) for i in covered(layers)}
    served = frozenset(ctx.widths) - unserved(_first_args(lm), ctx.widths, lm.norm.weight.device).keys()
    # every rank gets here together: SGLang's attach agreed first
    join_mori(get_parallel().tp_group.device_group)
    # the class's forward, bound now: SGLang's attach replaces the instance's afterwards
    original = type(model).forward.__get__(model, type(model))
    return _Built(model, args, served, original)


SPEC = MonoSpec(
    name="muse_spark_aklr",
    devices={"gfx950": DeviceLimits(widths=ROWS, tp_sizes=(TP,), resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.EXPERT_PARALLEL}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"aiter"}),
        server_args={
            "kv_cache_dtype": frozenset({"fp8_e4m3"}),
            "page_size": frozenset({PAGE}),
            "ep_size": frozenset({TP}),
            # the op is DFlash's verify step
            "speculative_algorithm": frozenset({"DFLASH"}),
            # the launches record no expert distribution
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config={"model_type": "muse_spark"},
        env={
            "SGLANG_USE_AITER": True,
            # the launches route with the model's own router
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=config_disable_reasons,
)
