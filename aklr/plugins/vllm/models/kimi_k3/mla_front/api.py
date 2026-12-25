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
and the ranks agree on the verdict; a count of rows a layer's check failed on, or the dispatcher declined there,
stays vLLM's. The check's floors are gross-error ones (vLLM's own GEMMs at ten rows and more are a rounding apart
from both the op and its reference).

The kernel keeps its runtime (its scratch, peer buffer, guard words and launch counters) in its own sources, one a
device and kernel package; the committed schemas share one package, so the group has one. A package's runtime is set
up at its first eager launch, which first gives its waits no less than vLLM lets a step run, nor than the kernel's own
first-launch allowance (the ranks' builds compile at their first launches), and watches the words a failed wait
leaves after every step (``failstop``): they stop vLLM before that step's output leaves it. A package no
eager launch has set up is not launched in a graph capture. Each distinct thing the front does is logged once
(``aklr MLA front ...``). ``AKLR_DISABLE=kimi_k3_mla_front@1.0`` hands every layer to vLLM.

After the front, at a step whose latent vLLM 0.34.0 merges before it projects it (``dcp_a2a_v_up_proj_lse_reduce``
below 8 rows: one request's 5), the value projection by this rank's heads of W_UV (vLLM's bmm) and the output gate
(aiter's fused_sigmoid_mul) are one launch: ``kimi_k3_mla_vc_output_gate``, the op of SGLang's Kimi-K3 route for the
same two steps, with vLLM's rounding: ``fp32_sigmoid`` where vLLM gates with fused_sigmoid_mul (which leaves the
sigmoid in float32), not where it multiplies by torch's bf16 sigmoid (AKLR loads every op package's schemas in either
framework).
For the length of vLLM's attention call the layer's DCP combine is ``_Merge``: vLLM's merge as it is
(``dcp_a2a_lse_reduce``) into the first rows of a latent of the op's rows, the projection left out. The front writes
the gate's rows into as many rows, and o_proj's input is the op's first rows: the op's committed schemas have
workloads at 1, 2, 4, 8, .. rows, so a step of 5 rows runs it at 8, whose last 3 rows are never read. The op waits
on no other rank, so each rank takes it or not alone; the merge is the same call on every rank either way. A layer's
first eager call of the front sets it up: this rank's heads of W_UV as the op takes them (made once), and the op
against vLLM's projection and gate at each count of rows it runs at for the front, on fresh operands, which also
warms those Points for the captures (vLLM makes no eager call at a capture's rows). A layer it does not take, or
``AKLR_DISABLE=kimi_k3_mla_vc_output_gate@1.0``, keeps vLLM's projection and gate (logged once: ``aklr MLA front
value projection + gate ...``).

At a step vLLM projects before it merges (from ``_V_UP_PROJ_FIRST_MIN_TOKENS`` rows on) and whose rows the schemas of
``kimi_k3_dsa_dcp_combine_vup_gate`` hold, vLLM's projection, its merge of the values and the output gate are that
op's one launch a rank (the op of the DSA layers' combine past 21 rows: the same roundings in the same places), into
vLLM's ``out``: for the length of the attention call the layer's DCP combine is ``_OneLaunch``. It is a collective.
vLLM runs an eager call's attention itself, so the route never holds such a step's partials: the front's eager call at
a count of rows and of requests (vLLM's warm-up pass in front of a capture) checks the op on fresh operands of those
shapes against vLLM's combine and gate (``dsa_attention``'s check of the DSA layers' combine, which also sets the op's
group up and watches it), the TP group agreeing; a capture hands the op only shapes so checked. Every other step is
vLLM's. ``AKLR_DISABLE=kimi_k3_dsa_dcp_combine_vup_gate@1.0`` keeps vLLM's."""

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
from aklr.plugins.sglang.models.kimi_k3.api import kimi_k3_mla_vc_output_gate
from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_MLA_VC_OUTPUT_GATE
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.api import kimi_k3_dsa_dcp_combine_vup_gate
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.contract import KIMI_K3_DSA_DCP_COMBINE_VUP_GATE
from aklr.plugins.vllm.models.kimi_k3.mla_front import failstop
from aklr.plugins.vllm.models.kimi_k3.mla_front.contract import KIMI_K3_MLA_FRONT

__all__ = ["check_combine", "combined_core", "forget_combines", "front", "kimi_k3_mla_front", "kv_lengths"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_HIDDEN, _HEADS, _QL, _KV, _ROPE, _NOPE, _GATE = 7168, 12, 1536, 512, 64, 128, 1536
_LAT = _QL + _KV + _ROPE
_VALUE = _GATE // _HEADS  # v_head_dim
_TP = 8
_GROUP_HEADS = _HEADS * _TP  # 96
# every layer's state, or why it is never the op's, by id(layer)
_LAYERS: dict[int, Any] = {}
# every layer's value projection + gate on kimi_k3_mla_vc_output_gate, or why it is vLLM's, by id(layer)
_VALUE_GATES: dict[int, Any] = {}
# every layer's operands of kimi_k3_dsa_dcp_combine_vup_gate, or why its combine is vLLM's, by id(layer)
_COMBINE_LAYERS: dict[int, Any] = {}
# the agreed verdict of each layer's check of that op, by (id(layer), rows, requests)
_COMBINE_CHECKS: dict[tuple[int, int, int], bool] = {}
# the agreed verdict of each layer's check, by (id(layer), rows): False also where the dispatcher declined it there
_CHECKED: dict[tuple[int, int], bool] = {}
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
    # the step's KV lengths and query offsets, as vLLM's attention hands them to its DCP combine
    seq_lens: torch.Tensor | None = None
    query_start_loc: torch.Tensor | None = None


def kv_lengths(metadata) -> tuple[torch.Tensor, torch.Tensor]:
    """A decode step's KV lengths and query offsets, the two operands vLLM's MLA attention hands its DCP combine for
    a model that is not sparse: the lengths live on the decode metadata, the offsets are the step's, cut to the decode
    requests. Read outright, so a vLLM whose metadata has neither raises ``AttributeError``."""
    return metadata.decode.seq_lens, metadata.query_start_loc[: metadata.num_decodes + 1]


def _step(layer, prefix, bank, delta) -> tuple[str | None, _Step | None]:
    """(why the step is not the op's, or None; what the step's front needs of vLLM's attention)."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    attn = layer.self_attn.mla_attn.mla_attn
    rows = prefix.shape[0]
    if rows not in _committed_rows():
        return f"rows {rows}", None
    metadata, _, kv_cache, slots = get_attention_context(attn.layer_name)
    if metadata is None:
        return "no decode metadata", None
    # vLLM's fields are read outright: a missing one declines the step and says which, never a silent None
    try:
        decode = metadata.decode
        if decode is None:
            return "no decode metadata", None
        if (metadata.num_prefills, metadata.num_decode_tokens, metadata.num_actual_tokens) != (0, rows, rows):
            return f"not a decode step of {rows} rows", None
        if decode.varlen_q_rows is not None or metadata.shardq is not None:
            return "varlen or sharded query rows", None
        heads = max(_GROUP_HEADS, int(decode.asm_decode_num_heads or 0))
        lens, starts = kv_lengths(metadata)
    except AttributeError as error:
        return f"the step's metadata lacks a field ({error})", None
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
    return None, _Step(kv_cache, slots, heads, lens, starts)


def _call(st: _Layer, prefix, delta, bank, kernel_heads, gate=None) -> dict:
    """The op's call on the step's operands, its outputs fresh (the gate's rows ``gate`` where given)."""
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
        "gate": new(rows, _GATE) if gate is None else gate,
    }


def _agreed(call: dict, capturing: bool) -> FallbackReason | None:
    """The dispatcher's verdict on the call, the same on every rank: None where every rank's serves it, else the
    reason of the first rank, in rank order, whose declines it. Asked of this call and agreed at every call that
    gets here, which every rank reaches at the same point: a layer's check, or a graph capture (a replayed step runs
    no host code), so what the dispatcher reads of the call's own tensors (strides, addresses) is this call's. Where
    it serves with a kernel package whose runtime is not set up yet, an eager call sets it up (collective: every
    rank at the same point) with its deadline and its fail-stop watch before its first launch, and a call in a graph
    capture is NOT_WARMED: no launch of the op is ever outside the watch."""
    from vllm.distributed import get_tp_group

    served = kimi_k3_mla_front.serving(**call)
    local = served.value if isinstance(served, FallbackReason) else None
    cpu_group = get_tp_group().cpu_group
    reasons = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(reasons, local, group=cpu_group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    if verdict is not None:
        return verdict
    package = served.misc["module_name"].rpartition(".")[0]
    device = call["prefix"].device
    if (device, package) not in _WATCHED:
        if capturing:
            rows = call["prefix"].shape[0]
            _once(
                f"declines {rows} rows in a graph capture: kernel package {package} is set up at an eager call first"
            )
            return FallbackReason.NOT_WARMED
        kernel = importlib.import_module(f"{package}.kernel")
        # no shorter than the kernel's own allowance for the ranks' first launches, which compile (as latent_moe's
        # and layer_post's watches keep their kernels' waits: the longer of the two)
        kernel.set_wait_seconds(device, _TP, max(kernel.DEADLINE_SECONDS, _step_seconds()))
        failstop.watch(kernel.failed_words(device, _TP))
        _WATCHED.add((device, package))
    return None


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
        _once("declines a layer with no MLA attention")
        return None
    if ranks.micro_batched():
        _once(
            "declines: the step runs as micro-batches, two launches in flight at once on one card's buffers"
        )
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
        if id(layer) not in _VALUE_GATES:
            _VALUE_GATES[id(layer)] = _value_gate(layer, i)
        if step.seq_lens is None or step.query_start_loc is None:
            _once(f"combine not checked at {rows} rows: the step has no KV lengths or query offsets")
        else:
            check_combine(layer, rows, step.seq_lens, step.query_start_loc, step.kernel_heads)
        return None
    if not _CHECKED.get((id(layer), rows), False):
        state = "its check failed or was declined" if (id(layer), rows) in _CHECKED else "unchecked"
        _once(f"declines {rows} rows on layer {i}: {state}")
        return None
    # the gate's rows as many as kimi_k3_mla_vc_output_gate's where it takes the step (the front writes the first)
    gate = prefix.new_empty(_gate_rows(layer, rows), _GATE)
    call = _call(st, prefix, delta, bank, step.kernel_heads, gate=gate[:rows])
    reason = _agreed(call, capturing)
    if reason is not None:
        _once(f"declines {rows} rows: {reason.value}")
        return None
    _served(call)
    _once(f"serves {rows} rows in a graph capture ({step.kernel_heads} kernel heads)")
    return _attend(layer, call, step, gate)


def _attend(layer, call: dict, step: _Step, gate: torch.Tensor):
    """vLLM's own from the op's outputs: its cache write, its attention from the decode kernel on, and its output
    gate; where the layer's value projection and gate are kimi_k3_mla_vc_output_gate's at the step's rows (``gate``
    has the op's rows then, the front's first), vLLM's attention up to the merged latent (``_Merge``), then the op."""
    from vllm import _custom_ops as ops

    attn = layer.self_attn.mla_attn.mla_attn
    rows = call["prefix"].shape[0]
    k_nope, k_pe = call["k_nope"], call["k_pe"]
    ops.concat_and_cache_mla(
        k_nope, k_pe, step.kv_cache, step.slots, kv_cache_dtype=attn.kv_cache_dtype, scale=attn._k_scale,
        skip_scale=attn._k_scale_float == 1.0,
    )  # fmt: skip
    # the query vLLM's attention is handed beside a prepared one: it reads its rows and dtype only
    query = k_nope.new_empty(rows, _HEADS, _NOPE + _ROPE)
    attention = functools.partial(
        attn,
        query,
        k_nope,
        k_pe.unsqueeze(1),
        output_shape=(rows, _GATE),
        mqa_q_prepared=call["q_packed"][:, :_GROUP_HEADS],
    )
    vg = _VALUE_GATES.get(id(layer))
    if not isinstance(vg, _ValueGate) or gate.shape[0] != vg.padded.get(rows):
        return combined_core(layer, attention, call["gate"], step.seq_lens)
    # vLLM's attention with the layer's combine merging the latent into the op's rows, for the length of the call
    manager = attn.dcp_manager
    merge = _Merge(manager.v_up_proj_combine, vg, rows, gate.shape[0])
    manager.v_up_proj_combine = merge
    try:
        core = attention()
    finally:
        manager.v_up_proj_combine = merge.combine
    if merge.latent is None:
        _once(
            f"value projection + gate: vLLM's attention of {rows} rows projected its latent itself; its gate after"
        )
        return _gated(core, call["gate"])
    out = kimi_k3_mla_vc_output_gate(
        latent=merge.latent, vc_weight=vg.vc_weight, gate=gate, fp32_sigmoid=vg.fp32_sigmoid
    )
    if isinstance(out, FallbackReason):
        _once(f"value projection + gate declines {rows} rows ({out.value}): vLLM's projection and gate")
        torch.bmm(
            merge.latent[:rows].transpose(0, 1), vg.heads, out=core.view(rows, _HEADS, _VALUE).transpose(0, 1)
        )
        return _gated(core, call["gate"])
    _once(f"value projection + gate serves {rows} rows in a graph capture (the op's {gate.shape[0]})")
    return out[:rows]


def _dsa():
    """``dsa_attention``, whose combine check and layer operands the K3 layers share: imported at the call, as it
    imports this module."""
    from aklr.plugins.vllm.models.kimi_k3 import dsa_attention

    return dsa_attention


def forget_combines() -> None:
    """Forget every layer's operands and checks of kimi_k3_dsa_dcp_combine_vup_gate (``dsa_attention.forget``
    forgets the agreed verdicts and the group): the next step checks anew. For a model reloaded in the process and
    for tests, never under a running step."""
    _COMBINE_LAYERS.clear()
    _COMBINE_CHECKS.clear()


def _why_not_combines(rows: int) -> str | None:
    """Why a step of ``rows`` rows keeps vLLM's combine and gate, or None: the op takes rows vLLM projects before it
    merges, as the op does, that the op's committed schemas hold, one call in flight."""
    from vllm.v1.attention.ops import dcp

    first = getattr(dcp, "_V_UP_PROJ_FIRST_MIN_TOKENS", None)
    if first is None:
        return "this vLLM has no _V_UP_PROJ_FIRST_MIN_TOKENS"
    if rows < first:
        return f"vLLM merges the latent before it projects below {first} rows"
    if rows not in _dsa()._combine_rows():
        return "no committed schema of the op at these rows"
    if ranks.micro_batched():
        return "the step runs as micro-batches"
    return None


def _combine_operands(vg, part, lse, gate, seq_lens, query_start_loc) -> tuple[tuple, dict]:
    """kimi_k3_dsa_dcp_combine_vup_gate's (args, kwargs) without ``out``: the operands vLLM's combine takes and the
    gate, every rank's alike."""
    part, lse, gate, lens, starts = ranks.aligned(part, lse, gate, seq_lens, query_start_loc)
    # vLLM's partials are the group's heads of its decode's buffer of 128: the op takes them as rows that far apart
    # (a dense tensor's rows are such too), marked on a view of them
    part = part.view(part.shape)
    part.is_strided_rows = True
    return (part, lse, vg.w_uv, gate), {
        "seq_lens": lens,
        "query_start_loc": starts,
        "tp_size": _TP,
        "base_e": vg.combine.keywords["is_lse_base_on_e"],
    }


def check_combine(
    layer, rows: int, seq_lens: torch.Tensor, query_start_loc: torch.Tensor, kernel_heads: int = _GROUP_HEADS
) -> bool:
    """Whether a capture may hand a step of ``rows`` rows and ``seq_lens``' requests of ``layer`` to
    kimi_k3_dsa_dcp_combine_vup_gate: at the first eager call of such a shape, the op against vLLM's combine and output
    gate, both on fresh operands, the verdict agreed over the TP group and the op's group set up (``dsa_attention``'s
    check). Every rank calls it at the same point. False, and vLLM's combine and gate for the shape, wherever it does
    not pass: a layer whose operands are not the op's, a call the dispatcher declines on any rank, a group that cannot
    be set up, or an out further from vLLM's than the check's floor on any rank (each logged once); none of these
    stops the server."""
    key = (id(layer), rows, seq_lens.shape[0])
    if key in _COMBINE_CHECKS:
        return _COMBINE_CHECKS[key]
    why = _why_not_combines(rows)
    if why is not None:
        _once(f"combine stays vLLM's at {rows} rows: {why}")
        return False
    dsa = _dsa()
    vg = _COMBINE_LAYERS.get(id(layer))
    if vg is None:
        try:
            vg = dsa._layer(layer.self_attn.mla_attn)
        except Exception as error:  # noqa: BLE001 (a layer that cannot say keeps vLLM's)
            vg = f"{type(error).__name__}: {error}"
        _COMBINE_LAYERS[id(layer)] = vg
        if isinstance(vg, str):
            _once(f"combine stays vLLM's: {vg}")
    if isinstance(vg, str):
        return False
    device = vg.w_uv.device
    generator = torch.Generator(device=device).manual_seed(rows)
    # laid out as vLLM's decode returns them: the group's heads of a buffer of ``kernel_heads``' rows
    part = torch.randn((rows, kernel_heads, _KV), generator=generator, device=device).to(torch.bfloat16)
    lse = torch.randn((rows, kernel_heads), generator=generator, device=device)
    part, lse = part[:, :_GROUP_HEADS], lse[:, :_GROUP_HEADS]
    gate = torch.randn((rows, _GATE), generator=generator, device=device).to(torch.bfloat16)
    lens = torch.ones_like(seq_lens)
    theirs = part.new_empty(rows, _GATE)
    vg.combine(part, lse, vg.w_uv, theirs, seq_lens=lens, query_start_loc=query_start_loc)
    args, kwargs = _combine_operands(vg, part, lse, gate, lens, query_start_loc)
    _COMBINE_CHECKS[key] = dsa._check_combine(vg, args, kwargs, key, _gated(theirs, gate))
    return _COMBINE_CHECKS[key]


class _OneLaunch:
    """A layer's DCP combine for one call of vLLM's attention at a checked step of ``gate``'s rows and ``requests``:
    kimi_k3_dsa_dcp_combine_vup_gate with the step's gate, into vLLM's ``out`` (``served``). Any other call is the
    combine's own."""

    def __init__(self, combine, vg, gate: torch.Tensor, requests: int):
        self.combine, self.vg, self.gate, self.requests, self.served = combine, vg, gate, requests, False

    def __call__(self, cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=None, query_start_loc=None):
        rows = self.gate.shape[0]
        lengths = seq_lens is not None and query_start_loc is not None
        # an LSE with a trailing dim of 1 as its view, which vLLM's merge takes too
        lse = cp_attn_lse.squeeze(-1) if cp_attn_lse.dim() == 3 else cp_attn_lse
        differs = [
            what
            for ok, what in (
                (not self.served, "a second call"),
                (w_uv.data_ptr() == self.vg.w_uv.data_ptr(), "W_UV"),
                (
                    tuple(cp_attn_out.shape) == (rows, _GROUP_HEADS, _KV),
                    f"partials {tuple(cp_attn_out.shape)}",
                ),
                (
                    cp_attn_out.dtype == torch.bfloat16
                    and cp_attn_out.stride()[1:] == (_KV, 1)
                    and cp_attn_out.stride(0) >= _GROUP_HEADS * _KV,
                    f"partials' dtype or strides {cp_attn_out.stride()}",
                ),
                (tuple(lse.shape) == (rows, _GROUP_HEADS), f"lse {tuple(cp_attn_lse.shape)}"),
                (
                    lse.dtype == torch.float32 and lse.stride(-1) == 1 and lse.stride(0) >= _GROUP_HEADS,
                    f"lse's dtype or strides {lse.dtype} {lse.stride()}",
                ),
                (tuple(out.shape) == (rows, _GATE) and out.is_contiguous(), f"out {tuple(out.shape)}"),
                (lengths, "no KV lengths or query offsets"),
                (
                    lengths
                    and (seq_lens.shape[0], query_start_loc.shape[0]) == (self.requests, self.requests + 1),
                    f"lengths of {None if not lengths else (seq_lens.shape[0], query_start_loc.shape[0])} for "
                    f"{self.requests} requests",
                ),
            )
            if not ok
        ]
        if differs:
            _once(f"combine stays vLLM's at {rows} rows: the call differs in {', '.join(differs)}")
            return self.combine(
                cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=seq_lens, query_start_loc=query_start_loc
            )
        args, kwargs = _combine_operands(
            self.vg, cp_attn_out, lse, self.gate.contiguous(), seq_lens, query_start_loc
        )
        ranks.served(
            kimi_k3_dsa_dcp_combine_vup_gate,
            args,
            {**kwargs, "out": out},
            "MLA combine + value projection + gate (kimi_k3_dsa_dcp_combine_vup_gate)",
            KIMI_K3_DSA_DCP_COMBINE_VUP_GATE.contract_id,
        )
        self.served = True
        return None


def combined_core(layer, attention, gate: torch.Tensor, seq_lens: torch.Tensor | None) -> torch.Tensor:
    """o_proj's input of ``layer``'s step of ``gate``'s rows from vLLM's ``attention`` and the gate logits: where
    ``check_combine`` passed the step's shape, with the layer's DCP combine the one-launch op (``_OneLaunch``) for the
    length of the call, whose out is gated already; else vLLM's attention and its gate."""
    rows = gate.shape[0]
    if seq_lens is None or not _COMBINE_CHECKS.get((id(layer), rows, seq_lens.shape[0])):
        why = (
            "no KV lengths" if seq_lens is None else f"no eager check passed for {seq_lens.shape[0]} requests"
        )
        _once(f"combine stays vLLM's at {rows} rows in a graph capture: {why}")
        return _gated(attention(), gate)
    manager = layer.self_attn.mla_attn.mla_attn.dcp_manager
    combine = manager.v_up_proj_combine
    swap = _OneLaunch(combine, _COMBINE_LAYERS[id(layer)], gate, seq_lens.shape[0])
    manager.v_up_proj_combine = swap
    try:
        core = attention()
    finally:
        manager.v_up_proj_combine = combine
    if swap.served:
        _once(f"combine + value projection + gate serves {rows} rows in a graph capture")
        return core
    _once(f"vLLM's attention of {rows} rows did not hand its combine to the op: vLLM's gate after it")
    return _gated(core, gate)


def _sigmoid_in_float32() -> bool:
    """Whether vLLM's output gate leaves its sigmoid in float32 (``_gated``): with its AITER ops, fused_sigmoid_mul
    does; torch's ``core * gate.sigmoid()`` rounds it to bf16 first."""
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.is_enabled()


def _gated(core, gate):
    """vLLM's output gate of o_proj's input, as its MLA wrapper applies it."""
    if _sigmoid_in_float32():
        from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

        return fused_sigmoid_mul(core, gate)
    return core * gate.sigmoid()


class _ValueGate(NamedTuple):
    """A layer's operands of kimi_k3_mla_vc_output_gate that do not change from step to step."""

    # W_UV of every rank's heads [96, 512, 128], as vLLM hands it to its combine
    w_uv: torch.Tensor
    # this rank's heads of it [12, 512, 128], as vLLM's projection reads them
    heads: torch.Tensor
    # the same as the op takes them [12, 128, 512], dense: made once
    vc_weight: torch.Tensor
    # the op's rows a step's are padded to, by the step's rows
    padded: dict[int, int]
    # whether vLLM's output gate leaves its sigmoid in float32, as the op then does
    fp32_sigmoid: bool = False


class _Merge:
    """A layer's DCP combine (``MLADCPManager.v_up_proj_combine``: ``dcp_a2a_v_up_proj_lse_reduce`` with its group
    and LSE base) for one call of vLLM's attention at a step of ``rows``: vLLM's merge of the latent as the combine
    makes it, into the first rows of ``latent`` (``padded`` rows), the projection by W_UV left to the op. Any other
    call is the combine's own."""

    def __init__(self, combine, vg: _ValueGate, rows: int, padded: int):
        self.combine, self.vg, self.rows, self.padded = combine, vg, rows, padded
        self.latent = None

    def __call__(self, cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=None, query_start_loc=None):
        from vllm.v1.attention.ops import dcp

        if (
            self.latent is not None
            or tuple(cp_attn_out.shape) != (self.rows, _GROUP_HEADS, _KV)
            or cp_attn_out.dtype != torch.bfloat16
            or w_uv.data_ptr() != self.vg.w_uv.data_ptr()
        ):
            return self.combine(
                cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=seq_lens, query_start_loc=query_start_loc
            )
        latent = cp_attn_out.new_empty(self.padded, _HEADS, _KV)
        dcp.dcp_a2a_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            self.combine.keywords["cp_group"],
            is_lse_base_on_e=self.combine.keywords["is_lse_base_on_e"],
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            out=latent[: self.rows],
        )
        self.latent = latent
        return None


@functools.cache
def _value_gate_rows(fp32_sigmoid: bool) -> tuple[int, ...]:
    """The rows kimi_k3_mla_vc_output_gate's committed schemas serve at this rank's 12 heads of 128 values with
    that ``fp32_sigmoid``."""
    rows = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_MLA_VC_OUTPUT_GATE.op_package)):
        data = json.loads(path.read_text())
        if data["contract_id"] != KIMI_K3_MLA_VC_OUTPUT_GATE.contract_id:
            continue
        axes = data["axes"]
        if data.get("attrs", {}).get("fp32_sigmoid", False) != fp32_sigmoid:
            continue
        if (axes["n_heads"]["value"], axes["v_head_dim"]["value"]) == (_HEADS, _VALUE):
            rows.update(w["axes"]["n_tokens"] for w in data["workloads"])
    return tuple(sorted(rows))


def _gate_rows(layer, rows: int) -> int:
    """The gate's rows the front writes at a step of ``rows``: the op's where it takes the layer's step, else the
    step's."""
    vg = _VALUE_GATES.get(id(layer))
    return vg.padded.get(rows, rows) if isinstance(vg, _ValueGate) else rows


def _value_gate_reason(layer) -> str | None:
    """Why a layer's value projection and gate are never the op's, from what does not change from step to step."""
    from vllm.v1.attention.ops import dcp

    attn = layer.self_attn.mla_attn.mla_attn
    combine = getattr(getattr(attn, "dcp_manager", None), "v_up_proj_combine", None)
    if (
        not isinstance(combine, functools.partial)
        or getattr(combine.func, "__name__", None) != "dcp_a2a_v_up_proj_lse_reduce"
        or combine.args
        or set(combine.keywords) != {"cp_group", "is_lse_base_on_e"}
    ):
        return f"its DCP combine is not vLLM's value projection with the merge ({combine!r})"
    w_uv = getattr(attn, "W_UV_dcp", None)
    if (
        w_uv is None
        or tuple(w_uv.shape) != (_GROUP_HEADS, _KV, _VALUE)
        or w_uv.dtype != torch.bfloat16
        or not w_uv.is_contiguous()
    ):
        return f"W_UV {None if w_uv is None else (tuple(w_uv.shape), w_uv.dtype, w_uv.stride())}"
    first = getattr(dcp, "_V_UP_PROJ_FIRST_MIN_TOKENS", 0)
    if not any(r < first for r in _committed_rows()):
        return f"no step the front serves merges its latent first (below {first} rows)"
    return None


def _value_gate(layer, i: int) -> _ValueGate | str:
    """The layer's value projection and gate on the op, set up at its first eager call of the front, or why they are
    vLLM's: this rank's heads of W_UV as the op takes them, and the op against vLLM's projection and gate at each
    count of rows it serves for the front, on fresh operands; that call also warms the op's Point for the captures."""
    from vllm.v1.attention.ops import dcp

    try:
        why = _value_gate_reason(layer)
    except Exception as error:  # noqa: BLE001 (a layer that cannot say keeps vLLM's)
        why = f"{type(error).__name__}: {error}"
    if why is not None:
        _once(f"value projection + gate stays vLLM's: {why}")
        return why
    attn = layer.self_attn.mla_attn.mla_attn
    combine = attn.dcp_manager.v_up_proj_combine
    rank = combine.keywords["cp_group"].rank_in_group
    w_uv = attn.W_UV_dcp
    heads = w_uv[rank * _HEADS : (rank + 1) * _HEADS]
    first = dcp._V_UP_PROJ_FIRST_MIN_TOKENS
    fp32 = _sigmoid_in_float32()
    padded = {
        r: next((p for p in _value_gate_rows(fp32) if p >= r), None) for r in _committed_rows() if r < first
    }
    vg = _ValueGate(w_uv, heads, heads.transpose(1, 2).contiguous(), {}, fp32)
    generator = torch.Generator(device=w_uv.device).manual_seed(i)
    for p in sorted({p for p in padded.values() if p is not None}):
        latent = torch.randn((p, _HEADS, _KV), generator=generator, device=w_uv.device).to(torch.bfloat16)
        gate = torch.randn((p, _GATE), generator=generator, device=w_uv.device).to(torch.bfloat16)
        ours = kimi_k3_mla_vc_output_gate(latent=latent, vc_weight=vg.vc_weight, gate=gate, fp32_sigmoid=fp32)
        if isinstance(ours, FallbackReason):
            _once(f"value projection + gate stays vLLM's at {p} rows: the dispatcher's verdict {ours.value}")
            continue
        theirs = latent.new_empty(p, _GATE)
        torch.bmm(latent.transpose(0, 1), heads, out=theirs.view(p, _HEADS, _VALUE).transpose(0, 1))
        db = _db(ours, _gated(theirs, gate))
        _once(
            f"value projection + gate checked layer {i} at {p} rows against vLLM's projection and gate "
            f"(rank {dist.get_rank()}): {db:.1f} dB" + ("" if db >= _BF16_DB else f"; layer {i} stays vLLM's")
        )
        if db >= _BF16_DB:
            vg.padded.update((r, q) for r, q in padded.items() if q == p)
    if not vg.padded:
        why = f"no step's rows it runs at for the front ({padded}, the op's rows by the step's) checked"
        _once(f"value projection + gate stays vLLM's: {why}")
        return why
    return vg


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
    the op serves (every row that many times over): the verdict of every rank together, by rows (``_CHECKED``). A
    count of rows the dispatcher declines (unmeasured, disabled: a verdict of the process's) is recorded as not
    served, so no later eager call runs vLLM's front for it again; vLLM's front runs only where the op does."""
    rows = prefix.shape[0]
    p0, b0, d0 = prefix.clone(), bank.clone(), delta.clone()
    ref = None
    for more in sorted(r for r in _committed_rows() if r % rows == 0):
        times = more // rows
        call = _call(st, _rep(prefix, times), _rep(delta, times), _rep(bank, times), step.kernel_heads)
        reason = _agreed(call, False)
        if reason is not None:
            _CHECKED[(id(layer), more)] = False
            _once(f"declines {more} rows: the dispatcher's verdict {reason.value}")
            continue
        if ref is None:
            ref = _vllms(layer, p0, b0, d0)
        _served(call)
        q8 = call["q_packed"]
        tiled = q8[:, torch.arange(q8.shape[1], device=q8.device) % _GROUP_HEADS]
        exact = {
            "prefix": torch.equal(call["prefix"], _rep(p0, times)),
            # bit for bit: the bank's rows past the layer's are never written (``new_empty``) and may hold NaN bits
            "bank": torch.equal(call["bank"].view(torch.int16), _rep(b0, times).view(torch.int16)),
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
