# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_mla_front's api, and the front of an MLA layer in the layer route (``layer_post.api._attention``).

Where the layer route serves a step (one request's 5 rows, two requests' 10), an MLA layer's attention side is vLLM's
attention-residual op and its MLA wrapper up to o_proj's input. ``front`` runs the wrapper's front on
``kimi_k3_mla_front`` instead: the attention residual with the layer before's output, fused_qkv_a, the norms, q_b, the
absorb, the packed fp8 query of every rank's heads, the k rows and the output gate in one launch a rank. Then vLLM's
own: its cache write of the k rows (``concat_and_cache_mla``, its fp8 cast), its MLA attention from the decode kernel
on, handed the packed query as a prepared one (``mqa_q_prepared``: the [rows, 96, 576] view of the 128-head rows,
which the AITER backend's padding reads as they are), and the output gate.

The launch waits inside itself on every other rank of the TP group, so a rank that serves a layer while another
declines it leaves the first waiting until its wait gives up. Every decision here reads only what is the same on
every rank (the layer's shapes and place, the step's rows and metadata, whether a graph is being captured) or is
agreed over the TP group: the layer's set-up, the dispatcher's verdict, and the check.

The front serves inside graph captures only, where vLLM records its decode steps. A layer's first eager call at a
count of rows the op serves (the route's check step, vLLM's warm-up pass in front of a capture) checks it: the op on
copies of the step's operands against vLLM's own front on the same, at the step's rows and at every multiple of them
the op serves (each row that many times over: a two-request step has no eager call of its own before its capture),
and the ranks agree on the verdict; a count of rows a layer's check failed on stays vLLM's. The check's floors are
gross-error ones (vLLM's own GEMMs at ten rows and more are a rounding apart from both the op and its reference).

The kernel keeps its runtime (its scratch, peer buffer, guard words and launch counters) in its own sources, one a
device and kernel package; the committed schemas share one package, so the group has one. A package's runtime is set
up at its first eager launch, which first gives its waits as long as vLLM lets a step run and watches the words a
failed wait leaves after every step (``failstop``): they stop vLLM before that step's output leaves it. A package no
eager launch has set up is not launched in a graph capture. Each distinct thing the front does is logged once
(``aklr MLA front ...``). ``AKLR_DISABLE=kimi_k3_mla_front@1.0`` hands every layer to vLLM."""

from __future__ import annotations

import functools
import importlib
import json
import logging
import math
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.models.kimi_k3.mla_front import failstop
from aklr.plugins.vllm.models.kimi_k3.mla_front.contract import KIMI_K3_MLA_FRONT

__all__ = ["front", "kimi_k3_mla_front"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_HIDDEN, _HEADS, _QL, _KV, _ROPE, _NOPE, _GATE = 7168, 12, 1536, 512, 64, 128, 1536
_LAT = _QL + _KV + _ROPE
_TP = 8
_GROUP_HEADS = _HEADS * _TP  # 96
# every layer's state, or why it is never the op's, by id(layer)
_LAYERS: dict[int, Any] = {}
# the agreed verdict of each layer's check, by (id(layer), rows)
_CHECKED: dict[tuple[int, int], bool] = {}
# the dispatcher's agreed verdict by key: (None, the serving kernel's package) where it serves, else (reason, None)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
# the kernel runtimes set up, with their deadline and fail-stop: by (device, kernel package)
_WATCHED: set[tuple[torch.device, str]] = set()
# the check's floors: only a gross error trips them (a rounding apart is far above)
_BF16_DB, _FP8_DB = 30.0, 20.0


@api(KIMI_K3_MLA_FRONT)
def kimi_k3_mla_front(
    prefix,
    delta,
    bank,
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    qkv_a_weight,
    q_a_norm_weight,
    kv_a_norm_weight,
    q_b_weight,
    kc_weight,
    g_weight,
    eps=1e-5,
    tp_size=8,
    n_blocks=8,
    write_bank=False,
    q_packed=None,
    k_nope=None,
    k_pe=None,
    gate=None,
): ...


def _once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr MLA front %s", message)


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The rows of the steps any committed schema of the op serves."""
    paths = committed_schema_paths(op_dir(KIMI_K3_MLA_FRONT.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def _step_seconds() -> int:
    """How long vLLM lets a step run: its executor's timeout on a worker's execute_model."""
    from vllm import envs

    return int(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)


def _all_ranks(ok: bool) -> bool:
    """Whether every rank of vLLM's TP group passed ``ok``; every rank calls it at the same point."""
    from vllm.distributed import get_tp_group

    cpu_group = get_tp_group().cpu_group
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


class _Layer(NamedTuple):
    """A layer's operands of the op that do not change from step to step."""

    weights: dict
    n_blocks: int
    write_bank: bool
    eps: float


def _layer_reason(layer) -> str | None:
    """Why a layer's front is never the op's, from what does not change from step to step (the same on every rank)."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import get_dcp_group
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.platforms import current_platform

    w = layer.self_attn.mla_attn
    attn = w.mla_attn
    dcp, tp = get_dcp_group(), get_tp_group()
    eps = {
        layer.self_attention_res_norm.variance_epsilon,
        layer.input_layernorm.variance_epsilon,
        w.q_a_layernorm.variance_epsilon,
        w.kv_a_layernorm.variance_epsilon,
    }
    checks = (
        (dist.is_initialized() and dist.get_world_size() == _TP, "a world of 8 ranks"),
        (tp.world_size == _TP and tp.rank_in_group == dist.get_rank(), "TP8 over the world"),
        (dcp.world_size == _TP and dcp.rank_in_group == dist.get_rank(), "DCP8 over the world"),
        (
            (w.q_lora_rank, w.kv_lora_rank, w.qk_nope_head_dim, w.qk_rope_head_dim, w.v_head_dim, w.num_heads)
            == (_QL, _KV, _NOPE, _ROPE, 128, _HEADS),
            "Kimi-K3's MLA shapes",
        ),
        (getattr(w, "_qkv_gate_fused", False) and w.g_proj is None, "the output gate fused into fused_qkv_a"),
        (
            w.rotary_emb is None and w.indexer is None and not w.dcp_q_replicate,
            "no RoPE, indexer or replicated q",
        ),
        (not getattr(w, "_fused_qk_prep", False), "no fused decode q prep"),
        (layer.self_attn.get_input_quant_key() is None, "a bf16 input to fused_qkv_a"),
        (
            type(attn.impl).__name__ == "AiterMLAImpl" and attn.impl.dcp_world_size == _TP,
            "ROCm AITER MLA under DCP8",
        ),
        (attn.kv_cache_dtype in ("fp8", "fp8_e4m3"), "an fp8 cache"),
        (current_platform.fp8_dtype() == torch.float8_e4m3fn, "float8_e4m3fn"),
        (attn.impl.supports_quant_query_input, "an fp8 query"),
        (not attn.use_pcp and attn.hisparse_cache is None, "no PCP or HiSparse"),
        (attn.kv_sharing_target_layer_name is None, "its own cache"),
        (
            attn.q_pad_num_heads is None and not getattr(attn, "use_shardq", False),
            "no query padding or sharding",
        ),
        (
            not attn.is_aiter_triton_fp8_bmm_enabled
            and not attn.is_aiter_triton_fp4_bmm_enabled
            and not getattr(attn, "is_amx_bmm_enabled", False),
            "a bf16 absorb (W_UK_T)",
        ),
        (
            getattr(attn, "_q_scale_float", None) == 1.0 and getattr(attn, "_k_scale_float", None) == 1.0,
            "scales 1",
        ),
        (layer.prev_valid_blocks in range(1, 9), "1 to 8 bank blocks"),
        (
            not layer.is_block_write_layer or layer.block_write_idx == layer.prev_valid_blocks,
            "the next block written",
        ),
        (len(eps) == 1, f"one epsilon for every norm (vLLM's are {sorted(eps)})"),
    )
    for ok, what in checks:
        if not ok:
            return f"needs {what}"
    for name, lin in (("fused_qkv_a", w.fused_qkv_a_proj), ("q_b", w.q_b_proj)):
        if not isinstance(lin.quant_method, UnquantizedLinearMethod) or lin.bias is not None:
            return f"{name} is {type(lin.quant_method).__name__}"
    tensors = (
        ("fused_qkv_a", w.fused_qkv_a_proj.weight, (_LAT + _GATE, _HIDDEN)),
        ("q_b", w.q_b_proj.weight, (_HEADS * (_NOPE + _ROPE), _QL)),
        ("q_a_layernorm", w.q_a_layernorm.weight, (_QL,)),
        ("kv_a_layernorm", w.kv_a_layernorm.weight, (_KV,)),
        ("self_attention_res_norm", layer.self_attention_res_norm.weight, (_HIDDEN,)),
        ("self_attention_res_proj", layer.self_attention_res_proj.weight.view(-1), (_HIDDEN,)),
        ("input_layernorm", layer.input_layernorm.weight, (_HIDDEN,)),
        ("W_UK_T", getattr(attn, "W_UK_T", None), (_HEADS, _NOPE, _KV)),
    )
    for name, t, shape in tensors:
        if t is None or tuple(t.shape) != shape or t.dtype != torch.bfloat16 or t.stride(-1) != 1:
            return f"{name} {None if t is None else (tuple(t.shape), t.dtype, t.stride())}"
    return None


def _set_up(layer) -> _Layer | str:
    """The layer's operands at its first eager call, agreed over the TP group, or why it is never the op's."""
    try:
        why = _layer_reason(layer) or (None if _committed_rows() else "no rows served")
    except Exception as error:  # noqa: BLE001 (a rank that cannot say is a rank that declines)
        why = f"{type(error).__name__}: {error}"
    agreed = _all_ranks(why is None)
    if why is None and not agreed:
        why = "another TP rank declines it"
    if why is not None:
        return why
    w, attn = layer.self_attn.mla_attn, layer.self_attn.mla_attn.mla_attn
    fused = w.fused_qkv_a_proj.weight
    weights = {
        "res_proj_weight": layer.self_attention_res_proj.weight.view(_HIDDEN),
        "res_norm_weight": layer.self_attention_res_norm.weight,
        "in_norm_weight": layer.input_layernorm.weight,
        # vLLM's one weight [q_a | kv_a | rope | gate]: row slices of it
        "qkv_a_weight": fused[:_LAT],
        "g_weight": fused[_LAT:],
        "q_a_norm_weight": w.q_a_layernorm.weight,
        "kv_a_norm_weight": w.kv_a_layernorm.weight,
        "q_b_weight": w.q_b_proj.weight,
        # W_UK_T [12, 128 nope, 512] as the op takes it, [12, 512, 128]: made once
        "kc_weight": attn.W_UK_T.transpose(1, 2).contiguous(),
    }
    return _Layer(
        weights,
        layer.prev_valid_blocks,
        bool(layer.is_block_write_layer),
        float(layer.input_layernorm.variance_epsilon),
    )


class _Step(NamedTuple):
    kv_cache: torch.Tensor
    slots: torch.Tensor
    kernel_heads: int


def _step(layer, prefix, bank, delta) -> tuple[str | None, _Step | None]:
    """(why the step is not the op's, or None; what the step's front needs of vLLM's attention)."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    attn = layer.self_attn.mla_attn.mla_attn
    rows = prefix.shape[0]
    if rows not in _committed_rows():
        return f"rows {rows}", None
    metadata, _, kv_cache, slots = get_attention_context(attn.layer_name)
    decode = getattr(metadata, "decode", None)
    if metadata is None or decode is None:
        return "no decode metadata", None
    if (metadata.num_prefills, metadata.num_decode_tokens, metadata.num_actual_tokens) != (0, rows, rows):
        return f"not a decode step of {rows} rows", None
    if decode.varlen_q_rows is not None or getattr(metadata, "shardq", None) is not None:
        return "varlen or sharded query rows", None
    heads = max(_GROUP_HEADS, int(getattr(decode, "asm_decode_num_heads", 0) or 0))
    if heads > 128:
        return f"{heads} kernel heads", None
    if slots is None or slots.numel() != rows or kv_cache is None or kv_cache.numel() == 0:
        return "no slot mapping or cache", None
    dense = (rows, _HIDDEN)
    for name, t in (("prefix", prefix), ("delta", delta)):
        if t is None or tuple(t.shape) != dense or t.dtype != torch.bfloat16 or not t.is_contiguous():
            return f"{name} {None if t is None else (tuple(t.shape), t.dtype, t.stride())}", None
    if bank.dim() != 3 or bank.shape[0] != rows or bank.shape[2] != _HIDDEN or bank.dtype != torch.bfloat16:
        return f"bank {tuple(bank.shape)} {bank.dtype}", None
    if bank.stride(2) != 1 or bank.stride(0) >= 2**31:
        return f"bank strides {bank.stride()}", None
    if layer.prev_valid_blocks != _LAYERS[id(layer)].n_blocks:
        return "the layer's bank blocks moved", None
    return None, _Step(kv_cache, slots, heads)


def _call(st: _Layer, prefix, delta, bank, kernel_heads) -> dict:
    """The op's call on the step's operands, its outputs fresh."""
    rows = prefix.shape[0]
    new = prefix.new_empty
    return {
        "prefix": prefix,
        "delta": delta,
        "bank": bank,
        **st.weights,
        "eps": st.eps,
        "tp_size": _TP,
        "n_blocks": st.n_blocks,
        "write_bank": st.write_bank,
        "q_packed": torch.empty(
            (rows, kernel_heads, _KV + _ROPE), dtype=torch.float8_e4m3fn, device=prefix.device
        ),
        "k_nope": new(rows, _KV),
        "k_pe": new(rows, _ROPE),
        "gate": new(rows, _GATE),
    }


def _agreed(call: dict, capturing: bool) -> FallbackReason | None:
    """The dispatcher's verdict on the call, the same on every rank: None where every rank's serves it, else the
    reason of the first rank, in rank order, whose declines it. Agreed at a key's first call, which every rank
    reaches at the same point, and kept for its later calls, but for NOT_WARMED. Where it serves with a kernel
    package whose runtime is not set up yet, an eager call sets it up (collective: every rank at the same point) with
    its deadline and its fail-stop watch before its first launch, and a call in a graph capture is NOT_WARMED: no
    launch of the op is ever outside the watch."""
    from vllm.distributed import get_tp_group

    rows = call["prefix"].shape[0]
    key = (
        call["prefix"].device,
        rows,
        call["n_blocks"],
        call["write_bank"],
        call["q_packed"].shape[1],
        capturing,
    )
    if key not in _VERDICTS:
        served = kimi_k3_mla_front.serving(**call)
        local = served.value if isinstance(served, FallbackReason) else None
        cpu_group = get_tp_group().cpu_group
        reasons = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(reasons, local, group=cpu_group)
        verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
        package = None if verdict is not None else served.misc["module_name"].rpartition(".")[0]
        if verdict is FallbackReason.NOT_WARMED:
            return verdict
        _VERDICTS[key] = (verdict, package)
    verdict, package = _VERDICTS[key]
    device = call["prefix"].device
    if verdict is None and (device, package) not in _WATCHED:
        if capturing:
            _once(
                f"declines {rows} rows in a graph capture: kernel package {package} is set up at an eager call first"
            )
            return FallbackReason.NOT_WARMED
        kernel = importlib.import_module(f"{package}.kernel")
        kernel.set_wait_seconds(device, _TP, _step_seconds())
        failstop.watch(kernel.failed_words(device, _TP))
        _WATCHED.add((device, package))
    return verdict


def _served(call: dict) -> dict:
    """The op's outputs on a call every rank's dispatcher agreed to serve: this rank declining it now would leave the
    others waiting in the launch, so it raises."""
    out = kimi_k3_mla_front(**call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"aklr MLA front: this rank's dispatcher declines ({out.value}) a call every TP rank's agreed to serve; "
            "the other ranks have launched it (AKLR_DISABLE=kimi_k3_mla_front@1.0 runs vLLM's front)"
        )
    return out


def front(model, i: int, positions, prefix, bank, delta):
    """o_proj's input (gated, this rank's heads) of MLA layer ``i`` from the op and vLLM's attention after it, or
    None where the layer's front is vLLM's own (its check runs here, at an eager call)."""
    layer = model.layers[i]
    if not hasattr(getattr(layer, "self_attn", None), "mla_attn"):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    st = _LAYERS.get(id(layer))
    if st is None:
        if capturing:
            _once(f"declines layer {i}: first reached inside a graph capture (it is set up at an eager call)")
            return None
        st = _LAYERS[id(layer)] = _set_up(layer)
    if isinstance(st, str):
        _once(f"declines: {st}")
        return None
    why, step = _step(layer, prefix, bank, delta)
    if why is not None:
        _once(f"declines: {why}")
        return None
    rows = prefix.shape[0]
    if not capturing:
        if (id(layer), rows) not in _CHECKED:
            _check(layer, i, st, prefix, bank, delta, step)
        return None
    if not _CHECKED.get((id(layer), rows), False):
        state = "its check failed" if (id(layer), rows) in _CHECKED else "unchecked"
        _once(f"declines {rows} rows on layer {i}: {state}")
        return None
    call = _call(st, prefix, delta, bank, step.kernel_heads)
    reason = _agreed(call, capturing)
    if reason is not None:
        _once(f"declines {rows} rows: {reason.value}")
        return None
    _served(call)
    _once(f"serves {rows} rows in a graph capture ({step.kernel_heads} kernel heads)")
    return _attend(layer, call, step)


def _attend(layer, call: dict, step: _Step):
    """vLLM's own from the op's outputs: its cache write, its attention from the decode kernel on, and its output
    gate."""
    from vllm import _custom_ops as ops
    from vllm._aiter_ops import rocm_aiter_ops

    attn = layer.self_attn.mla_attn.mla_attn
    rows = call["prefix"].shape[0]
    k_nope, k_pe = call["k_nope"], call["k_pe"]
    ops.concat_and_cache_mla(
        k_nope, k_pe, step.kv_cache, step.slots, kv_cache_dtype=attn.kv_cache_dtype, scale=attn._k_scale,
        skip_scale=attn._k_scale_float == 1.0,
    )  # fmt: skip
    # the query vLLM's attention is handed beside a prepared one: it reads its rows and dtype only
    query = k_nope.new_empty(rows, _HEADS, _NOPE + _ROPE)
    core = attn(
        query,
        k_nope,
        k_pe.unsqueeze(1),
        output_shape=(rows, _GATE),
        mqa_q_prepared=call["q_packed"][:, :_GROUP_HEADS],
    )
    if rocm_aiter_ops.is_enabled():
        from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

        return fused_sigmoid_mul(core, call["gate"])
    return core * call["gate"].sigmoid()


def _vllms(layer, prefix, bank, delta) -> dict:
    """vLLM's own front of the layer on these tensors (written as vLLM's ops write them): the gate, the gathered fp8
    query of every rank's heads, the normed KV latent and the rope."""
    from vllm.models.kimi_k3.amd.linear import _apply_attn_res

    w = layer.self_attn.mla_attn
    attn = w.mla_attn
    x = _apply_attn_res(
        prefix, bank, layer.self_attention_res_proj, layer.self_attention_res_norm, layer.prev_valid_blocks,
        delta=delta, output_norm=layer.input_layernorm,
        block_write_idx=layer.block_write_idx if layer.is_block_write_layer else -1, quant_key=None,
    )  # fmt: skip
    qkv = w.fused_qkv_a_proj(x)[0]
    lat, gate = qkv.split([_LAT, _GATE], dim=-1)
    q_c, kv_c, k_pe = lat.split([_QL, _KV, _ROPE], dim=-1)
    q_in, kv_n = w._normalize_q_kv(q_c, kv_c)
    q = w.q_b_proj(q_in)[0].view(-1, _HEADS, _NOPE + _ROPE)
    return {"gate": gate, "q": attn._prepare_mqa_query(q, qrep_decode=False), "k_nope": kv_n, "k_pe": k_pe}


def _db(ours, theirs) -> float:
    a, b = ours.double().flatten(), theirs.double().flatten()
    err, sig = (a - b).square().sum().item(), b.square().sum().item()
    if not (math.isfinite(err) and math.isfinite(sig)):
        return math.nan
    return math.inf if err == 0 else 10 * math.log10(sig / err) if sig > 0 else -math.inf


def _rep(t, times: int):
    """``t``'s rows ``times`` times over, dense."""
    return t.repeat(times, *([1] * (t.dim() - 1))).contiguous()


def _check(layer, i: int, st: _Layer, prefix, bank, delta, step: _Step) -> None:
    """The op against vLLM's own front on copies of the step's operands, at the step's rows and each multiple of them
    the op serves (every row that many times over): the verdict of every rank together, by rows (``_CHECKED``)."""
    rows = prefix.shape[0]
    p0, b0, d0 = prefix.clone(), bank.clone(), delta.clone()
    ref = _vllms(layer, p0, b0, d0)
    for more in sorted(r for r in _committed_rows() if r % rows == 0):
        times = more // rows
        call = _call(st, _rep(prefix, times), _rep(delta, times), _rep(bank, times), step.kernel_heads)
        reason = _agreed(call, False)
        if reason is not None:
            _once(f"declines {more} rows: the dispatcher's verdict {reason.value}")
            continue
        _served(call)
        q8 = call["q_packed"]
        tiled = q8[:, torch.arange(q8.shape[1], device=q8.device) % _GROUP_HEADS]
        exact = {
            "prefix": torch.equal(call["prefix"], _rep(p0, times)),
            "bank": torch.equal(call["bank"], _rep(b0, times)),
            "heads past 96": torch.equal(q8.view(torch.uint8), tiled.view(torch.uint8)),
        }
        figures = {
            "q": (_db(q8[:, :_GROUP_HEADS].float(), _rep(ref["q"], times).float()), _FP8_DB),
            "k_nope": (_db(call["k_nope"], _rep(ref["k_nope"], times)), _BF16_DB),
            "k_pe": (_db(call["k_pe"], _rep(ref["k_pe"], times)), _BF16_DB),
            "gate": (_db(call["gate"], _rep(ref["gate"], times)), _BF16_DB),
        }
        ok = all(exact.values()) and all(db >= floor for db, floor in figures.values())
        agreed = _all_ranks(ok)
        _CHECKED[(id(layer), more)] = agreed
        _once(
            f"checked layer {i} at {more} rows against vLLM's front (rank {dist.get_rank()}): "
            + ", ".join(f"{k} {db:.1f} dB" for k, (db, _) in figures.items())
            + (
                "; " + ", ".join(f"{k} not exact" for k, v in exact.items() if not v)
                if not all(exact.values())
                else ""
            )
            + ("" if agreed else f"; layer {i} stays vLLM's at {more} rows")
        )
