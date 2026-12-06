# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA prologue op's api and its vLLM routes.

A DSA layer's multi-stream decode (vLLM's ``models/kimi_k3/amd/dsa.py``, its Kimi-K3.1 image) asks, as it forks
(``_ms_fork``), whether amd_kernels' prologue takes the step (``akr_dsa.prologue_runtime_ok``). Where it does,
``_ms_prologue`` calls ``akr_dsa.prologue_a`` on the extended qkv_a projection for the q and kv norms, the KV insert,
the index key's LayerNorm and store and the head weights in one launch, the layer skips its own KV insert and its
auxiliary stream's key and head-weight GEMMs, and ``_ms_indexer`` prepares the index queries on that stream
(``akr_dsa.prologue_b``). amd_kernels' ``prologue_a`` takes KV blocks of 64 tokens only: vLLM's packed block row is
of more (1152 under the daily recipe), so vLLM answers no at every step and runs the launches apart.

The three routes answer yes there and run two ops for vLLM's two calls. ``_prologue_a`` runs this op on the main
stream: the norms, the KV insert, the key's LayerNorm, and the head weights as rows of their own. ``_prologue_b``
is the index's preparation on the auxiliary stream, ``kimi_k3_fp4_indexer_decode_prep`` as vLLM's unprepared
``_fp4_indexer`` route runs it: the key store (of this op's normalized keys), the top-k reset, the query
quantization and the scaled head weights, written into the tensor ``_prologue_a`` handed vLLM as its index weights.
The key store is not this op's: the index pages lie in the same block rows as the KV blocks, and a call that wrote
both would hold two tensors that share their bytes' range, which AKLR's dispatch declines.

vLLM calls ``_fp4_indexer`` right after ``prologue_b``, with what it returned, and that function's route runs the
whole indexer of such a step in one launch (``kimi_k3_fp4_indexer_decode``: the preparation, the scores and the
top-k). So inside a graph capture ``_prologue_b`` launches nothing: it names the preparation to that route
(``deferred_prep``) and hands vLLM its outputs unwritten; the route runs the whole indexer on this op's keys and
head weights, else the preparation into those outputs and vLLM's prepared entry, as before. Outside a capture
``_prologue_b`` runs the preparation itself and names it to the route as done, which runs the whole indexer after
it where that op serves: a Point serves inside a capture only once it ran outside one, so the eager step before a
capture runs both ops, and the capture has either to take.

``_prologue_runtime_ok`` hands the question back to vLLM where its own answer is yes (amd_kernels' prologue keeps
the step) and where the step is not one vLLM's prologue path can take whatever the kernels: the layer's weights are
not extended or the PROLOGUE switch is off, a slot mapping is missing or holds more index slots than the step has
rows, or the three norms do not share one epsilon. It also hands it back where either op would not serve
its call, asked with stand-ins of the tensors that do not exist yet: other shapes and dtypes, caches or slot
mappings off AKLR's layout (or KV blocks not whole 4 bytes apart), a row count without a measured workload, a Point
not yet run outside a capture.

A step whose rows span several of vLLM's index score tiles (233 rows a tile at Kimi-K3.1's serving: 47 and 48
requests of 5 rows) is one vLLM's prologue path does not take, since ``_fp4_indexer`` scores prepared queries as
one tile. The route takes it where kimi_k3_fp4_indexer_decode would run the step's whole indexer (a row's scores
and top-k are its own, whatever the tiles), asked at the fork in the preparation's place: ``_prologue_b`` then
names the preparation to _fp4_indexer's route as one only the whole indexer may take, outside a capture too (that
op's Point runs there, the preparation's never), and that route stops the step rather than hand it to vLLM's
prepared entry. The line it logs then names the op and, for a call out of the op's contract, the
rule that declines it. ``_prologue_a`` and ``_prologue_b`` run the ops only for a layer whose fork the route
answered, and are amd_kernels' own otherwise. ``AKLR_DISABLE=kimi_k3_dsa_prologue@1.0`` leaves every step to
vLLM.

The layer kernels' route (``layer_post.api``) runs a DSA layer's head, this op's stretch with the launches around
it, as one op of its own (``kimi_k3_dsa_pre``) before it calls vLLM's forward of the layer. It hands that op's
tensors over here (``hand_over``), having asked whether the step is one this route would answer
(``handed_reason``: the same step, but for this op's own verdict): the layer's next fork is then answered yes
without a question, ``_prologue_a`` hands vLLM the tensors handed over in place of this op's, with no launch, and
``_prologue_b`` prepares the index from them as from this op's. What vLLM's forward did not take the caller
withdraws (``withdraw``)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_mid import api as dsa_mid
from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.contract import KIMI_K3_DSA_PROLOGUE
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep import api as decode_prep
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import KIMI_K3_FP4_INDEXER_DECODE_PREP

__all__ = ["declined_rule", "hand_over", "handed_reason", "kimi_k3_dsa_prologue", "withdraw"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
_GROUP = "kimi_k3.dsa_prologue"
_AKR_DSA = "vllm.models.kimi_k3.amd.akr_dsa"
# AKLR takes tensors whose first byte is 16-byte aligned
_ALIGN = 16
_SEEN: set[str] = set()


@dataclass
class _Step:
    """A layer's step the fork route answered: what ``_prologue_b`` takes over from ``_prologue_a``. The tensors
    stay here until the layer's next fork, past the auxiliary stream's reads of them. ``handed``: the prologue's
    (q_c, kv_c, normalized keys, head weights) where another op ran it (``hand_over``), until ``_prologue_a``
    takes them."""

    index_slots: Any
    weight_scale: float
    key: Any = None
    weights: Any = None
    scaled: Any = None
    is_prepared: bool = False
    handed: tuple | None = None
    # whether the rows are within one of vLLM's index score tiles (else the whole indexer alone takes the step)
    one_tile: bool = True


# the layers (ids of their wrappers) whose last fork the route answered
_TAKEN: dict[int, _Step] = {}
# the layers whose next fork another op's prologue answers (``hand_over``): its tensors
_HANDED: dict[int, tuple] = {}


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a step back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr DSA prologue route falls back: %s", reason)


def _capturing(tensor) -> bool:
    """Whether the stream ``tensor``'s kernels are launched on is being captured into a CUDA graph."""
    import torch

    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


@api(KIMI_K3_DSA_PROLOGUE)
def kimi_k3_dsa_prologue(
    qkv,
    q_norm_weight,
    kv_norm_weight,
    key_norm_weight,
    key_norm_bias,
    kv_cache,
    kv_slots,
    storage="row_major",
    eps=1e-5,
    q_c=None,
    kv_c=None,
    index_key=None,
    index_weights=None,
): ...


def declined_rule(contract, call: dict, variant: str) -> str:
    """Which rule of AKLR's dispatch key a call of ``contract`` in layout ``variant`` breaks, of the ones about a
    tensor by itself or two tensors together: its dtype, its first byte's alignment, its strides in the variant's
    layout, and a tensor the op writes (a mutable input, an output the caller passes) sharing its bytes' range
    [first byte, first byte + nbytes) with another. A call that breaks none of them is out of the contract by its
    shapes, scalars or constraints."""
    layouts = contract.layout_variants.by_name[variant]
    tensors = {n: t for n in (*contract.inputs, *contract.outputs) if hasattr(t := call.get(n), "data_ptr")}
    for name, tensor in tensors.items():
        dtype = str(tensor.dtype).removeprefix("torch.")
        allowed = [d.value for d in contract.tensors()[name].dtype.any_of or ()]
        if allowed and dtype not in allowed:
            return f"{name} is {dtype}, not {' or '.join(allowed)}"
        if tensor.data_ptr() % _ALIGN:
            return f"{name}'s first byte is {tensor.data_ptr() % _ALIGN} past a multiple of {_ALIGN}"
        shape, stride = tuple(tensor.shape), tuple(tensor.stride())
        if layouts.layout_of(name).kind == "strided_rows":
            is_stored = stride[1:] == (shape[2], 1) and stride[0] >= shape[1] * shape[2]
        else:
            is_stored = tensor.is_contiguous()
        if not is_stored:
            return f"{name}'s strides {stride} of shape {shape} are not {layouts.layout_of(name).kind}'s"
    written = [n for n in (*contract.mutable_inputs, *contract.outputs) if n in tensors]
    for name in written:
        first, size = tensors[name].data_ptr(), tensors[name].nbytes
        for other, tensor in tensors.items():
            if (
                other != name
                and first < tensor.data_ptr() + tensor.nbytes
                and tensor.data_ptr() < first + size
            ):
                return (
                    f"{name}, which the op writes, shares its bytes' range with {other}: {size} bytes from its "
                    f"first, {other}'s {tensor.nbytes} from {tensor.data_ptr() - first} bytes on"
                )
    return "its shapes, scalars or constraints (no dtype, alignment, stride or shared-range rule)"


def _operands(w, qkv, kv_cache, kv_slots) -> dict:
    """This op's call of layer ``w``'s prologue on ``qkv``."""
    norm = w.indexer.k_index_norm
    return dict(
        qkv=qkv,
        q_norm_weight=w.q_a_layernorm.weight.data,
        kv_norm_weight=w.kv_a_layernorm.weight.data,
        key_norm_weight=norm.weight_bf16,
        key_norm_bias=norm.bias_bf16,
        kv_cache=kv_cache,
        kv_slots=kv_slots,
        storage="strided_rows",
        eps=float(w.q_a_layernorm.variance_epsilon),
    )


def _prep_operands(index_q, key, index_slots, weights, ind_cache, topk, weight_scale, scaled) -> dict:
    """kimi_k3_fp4_indexer_decode_prep's call for the step's index: the queries, the normalized keys of the slot
    mapping's tokens, the head weights, the index cache and the rows' top-k ids; the scaled head weights go into
    ``scaled``."""
    rows = index_q.shape[0]
    return dict(
        q=index_q,
        keys=key[: index_slots.numel()],
        slots=index_slots,
        weights=weights,
        cache=ind_cache,
        indices=topk[:rows],
        storage="strided_rows",
        weight_scale=weight_scale,
        q_weights=scaled,
    )


def _layout(call: dict) -> str:
    return ", ".join(
        f"{name} {tuple(t.shape)}/{tuple(t.stride())} {str(t.dtype).removeprefix('torch.')}"
        for name, t in call.items()
        if hasattr(t, "data_ptr")
    )


def _op_declines(name: str, contract, op, call: dict) -> FallbackReason | None:
    """Why ``op`` would not serve ``call``, logged with the rule where the call is out of its contract."""
    reason = op.fallback_reason(**call)
    if reason is not None:
        rule = (
            f" ({declined_rule(contract, call, 'strided_rows')})"
            if reason is FallbackReason.OUT_OF_CONTRACT
            else ""
        )
        _once(f"{name} would not serve: {reason.value}{rule}: {_layout(call)}")
    return reason


def _path_step(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots) -> FallbackReason | _Step:
    """Why the step is not one vLLM's prologue path takes on AKLR's ops whatever their verdicts, or the step."""
    from vllm.models.kimi_k3.amd import akr_dsa
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_tile_size

    if original(_prologue_runtime_ok)(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots):
        return FallbackReason.OUT_OF_CONTRACT  # amd_kernels' prologue takes the step
    weights = getattr(w, "akr_w", None)
    if weights is None or not weights.prologue or not akr_dsa.on("PROLOGUE") or rows <= 0:
        return FallbackReason.OUT_OF_CONTRACT
    if kv_slots is None or ind_slots is None:
        return FallbackReason.OUT_OF_CONTRACT
    # _fp4_indexer's prepared entry asserts every key within the rows handed over
    if ind_slots.numel() > rows:
        _once(f"{ind_slots.numel()} index slots in {rows} rows")
        return FallbackReason.OUT_OF_CONTRACT
    index = w.indexer
    tile_rows = decode_tile_size(index.max_model_len, table_width, index.topk_tokens, index.index_num_heads)
    eps = float(w.q_a_layernorm.variance_epsilon)
    if float(w.kv_a_layernorm.variance_epsilon) != eps or float(index.k_index_norm.eps) != eps:
        _once("the q, kv and key norms do not share one epsilon")
        return FallbackReason.OUT_OF_CONTRACT
    if kv_cache.dim() == 3 and kv_cache.stride(0) % 4:
        # the kernel stores a record's bytes four at a time (vLLM's blocks are whole records apart)
        _once(f"KV blocks {kv_cache.stride(0)} bytes apart, not whole 4 bytes")
        return FallbackReason.OUT_OF_CONTRACT
    return _Step(
        ind_slots, index.indexer_weight_scale * index.index_softmax_scale, one_tile=rows <= tile_rows
    )


def _stand_in(like, *shape, dtype=None):
    """A tensor that does not exist yet (the projection, the queries, an op's outputs), at its shape on ``like``'s
    device: the ops are asked on these, with the real caches, slot mappings and top-k rows."""
    import torch

    return torch.empty(shape, dtype=torch.bfloat16 if dtype is None else dtype, device=like.device)


def _prep_declines(w, step: _Step, rows, ind_cache) -> FallbackReason | None:
    """Why kimi_k3_fp4_indexer_decode_prep would not serve the step's index preparation."""
    import torch

    index = w.indexer
    heads, dim = index.index_num_heads, index.index_head_dim
    return _op_declines(
        "kimi_k3_fp4_indexer_decode_prep",
        KIMI_K3_FP4_INDEXER_DECODE_PREP,
        decode_prep.kimi_k3_fp4_indexer_decode_prep,
        _prep_operands(
            _stand_in(ind_cache, rows, heads, dim),
            _stand_in(ind_cache, rows, dim),
            step.index_slots,
            _stand_in(ind_cache, rows, heads),
            ind_cache,
            index.topk_indices_buffer,
            step.weight_scale,
            _stand_in(ind_cache, rows, heads, dtype=torch.float32),
        ),
    )


def _whole_declines(w, step: _Step, rows, ind_cache) -> FallbackReason | None:
    """Why kimi_k3_fp4_indexer_decode would not run the whole indexer of a step of several score tiles, which no
    preparation can take."""

    index = w.indexer
    heads, dim = index.index_num_heads, index.index_head_dim
    reason = decode_prep.whole_declines(
        _stand_in(ind_cache, rows, heads, dim),
        _stand_in(ind_cache, rows, dim)[: step.index_slots.numel()],
        step.index_slots,
        _stand_in(ind_cache, rows, heads),
        ind_cache,
        index.topk_indices_buffer,
        index.dcp_scores,
        index.k_cache.prefix,
        index.max_model_len,
        step.weight_scale,
    )
    if reason is not None:
        _once(
            f"{rows} rows in several index score tiles, whose whole indexer kimi_k3_fp4_indexer_decode would not "
            f"run ({reason.value}): index cache {tuple(ind_cache.shape)}/{tuple(ind_cache.stride())} "
            f"{str(ind_cache.dtype).removeprefix('torch.')}"
        )
    return reason


def _stays_vllms(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots) -> FallbackReason | _Step:
    """Why the step's prologue stays vLLM's, or the step where the two ops take it."""
    step = _path_step(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots)
    if isinstance(step, FallbackReason):
        return step
    reason = _op_declines(
        "kimi_k3_dsa_prologue",
        KIMI_K3_DSA_PROLOGUE,
        kimi_k3_dsa_prologue,
        _operands(w, _stand_in(kv_cache, rows, w.fused_qkv_a_proj.weight.shape[0]), kv_cache, kv_slots),
    )
    if reason is None:
        reason = (
            _prep_declines(w, step, rows, ind_cache)
            if step.one_tile
            else _whole_declines(w, step, rows, ind_cache)
        )
    return step if reason is None else reason


def handed_reason(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots) -> FallbackReason | None:
    """None where layer ``w``'s step is one whose prologue can be handed over (``hand_over``): one vLLM's prologue
    path takes (what ``_ms_fork`` asks amd_kernels' prologue about, as the fork route reads it: amd_kernels'
    answer no, the weights extended and the switch on, both slot mappings, one index score tile, one epsilon, KV
    blocks whole 4 bytes apart) with the index's preparation served by kimi_k3_fp4_indexer_decode_prep. Else why
    not. kimi_k3_dsa_prologue is not asked: a handed step does not run it."""
    step = _path_step(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots)
    if isinstance(step, FallbackReason):
        return step
    if not step.one_tile:
        _once(f"{rows} rows in several index score tiles: no prologue is handed over for them")
        return FallbackReason.OUT_OF_CONTRACT
    return _prep_declines(w, step, rows, ind_cache)


def hand_over(w, q_c, kv_c, index_key, index_weights) -> None:
    """Layer ``w``'s next fork is answered by a prologue that ran already: its q_c, kv_c, normalized index keys
    and head weights as kimi_k3_dsa_prologue returns them, the KV records stored (kimi_k3_dsa_pre, by the layer
    kernels' route, for a step ``handed_reason`` has no reason against). The caller runs vLLM's forward of the
    layer next, and withdraws what it did not take (``withdraw``)."""
    _HANDED[id(w)] = (q_c, kv_c, index_key, index_weights)


def withdraw(w) -> bool:
    """Forget layer ``w``'s hand-over; whether vLLM's forward had left it untaken (it asked no fork of the layer,
    or no prologue after it): the forward then ran on tensors the handed prologue was to stand for."""
    untaken = _HANDED.pop(id(w), None) is not None
    step = _TAKEN.get(id(w))
    if step is not None and step.handed is not None:
        del _TAKEN[id(w)]
        untaken = True
    return untaken


@vllm_route(
    "vllm.models.kimi_k3.amd.dsa._ms_fork",
    f"{_AKR_DSA}.prologue_runtime_ok",
    versions=_VERSIONS,
    group=_GROUP,
)
def _prologue_runtime_ok(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots):
    """Whether the step's prologue is the fused one: yes where the two ops take it (``_prologue_a`` and
    ``_prologue_b`` then run them) and where it was handed over (``hand_over``: it ran already), vLLM's own answer
    otherwise."""
    _TAKEN.pop(id(w), None)
    handed = _HANDED.pop(id(w), None)
    if handed is not None:
        index = w.indexer
        _TAKEN[id(w)] = _Step(
            ind_slots, index.indexer_weight_scale * index.index_softmax_scale, handed=handed
        )
        return True
    step = _stays_vllms(w, rows, table_width, kv_cache, kv_slots, ind_cache, ind_slots)
    if isinstance(step, FallbackReason):
        return step
    _TAKEN[id(w)] = step
    return True


def _stop(what: str, reason: FallbackReason, contract, call: dict) -> RuntimeError:
    """The fork's yes is binding: the layer has skipped its key and head-weight GEMMs and will skip its KV insert,
    and amd_kernels' prologue would address this cache's blocks as 64 tokens. A call an op declines after all (a
    tensor off the layout the fork assumed: dense rows, 16-byte aligned) therefore stops the step."""
    rule = (
        f" ({declined_rule(contract, call, 'strided_rows')})"
        if reason is FallbackReason.OUT_OF_CONTRACT
        else ""
    )
    return RuntimeError(
        f"aklr: the DSA prologue answered the fork and {what} declines its call ({reason.value}{rule}): "
        f"{_layout(call)}; AKLR_DISABLE=kimi_k3_dsa_prologue@1.0 leaves the prologue to vLLM"
    )


@vllm_route(
    "vllm.models.kimi_k3.amd.dsa._ms_prologue",
    f"{_AKR_DSA}.prologue_a",
    versions=_VERSIONS,
    group=_GROUP,
)
def _prologue_a(w, qkv, kv_cache, kv_slots, ind_cache, ind_slots):
    """vLLM's (q_c, kv_c_normed, index weights) with the KV insert done, as the op, for a layer whose fork
    ``_prologue_runtime_ok`` answered; amd_kernels' prologue_a for any other. The index weights are a tensor
    ``_prologue_b`` fills on the auxiliary stream, before the scores read it. A step handed over is answered from
    its tensors: its prologue ran already, and ``qkv`` is not read."""
    import torch

    step = _TAKEN.get(id(w))
    if step is None or step.key is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if step.handed is not None:
        outputs, step.handed = step.handed, None
    else:
        call = _operands(w, qkv, kv_cache, kv_slots)
        outputs = kimi_k3_dsa_prologue(**call)
        if isinstance(outputs, FallbackReason):
            del _TAKEN[id(w)]
            raise _stop("kimi_k3_dsa_prologue", outputs, KIMI_K3_DSA_PROLOGUE, call)
    q_c, kv_c, step.key, step.weights = outputs
    step.scaled = torch.empty(step.weights.shape, dtype=torch.float32, device=qkv.device)
    return q_c, kv_c, step.scaled


@vllm_route(
    "vllm.models.kimi_k3.amd.dsa._ms_indexer",
    f"{_AKR_DSA}.prologue_b",
    versions=_VERSIONS,
    group=_GROUP,
)
def _prologue_b(w, index_q, topk, ind_cache):
    """vLLM's (query payload, query scales) for _fp4_indexer's prepared entry, for a layer whose ``_prologue_a``
    ran the op or took a prologue handed over; amd_kernels' prologue_b for any other. The index's preparation
    (kimi_k3_fp4_indexer_decode_prep: the keys stored, the top-k rows reset, the queries quantized, the index
    weights filled) is named to _fp4_indexer's route, which vLLM calls next with what this returns and which runs
    the whole indexer of the step in one launch where that op serves it:

    - inside a graph capture nothing is launched here: the payload and scales are tensors nothing has written,
      and that route runs the whole indexer, else this preparation into them and vLLM's prepared entry;
    - outside one the preparation runs here, as a Point must before a capture takes it, and that route runs the
      whole indexer after it (so that op's Point ran outside a capture too), else vLLM's prepared entry;
    - where that route is not hooked the preparation runs here and vLLM's prepared entry takes it.

    Where ``kimi_k3_dsa_mid`` ran the layer's index already (``dsa_mid.api.hand_over``: the index query is then
    the tensor it gave, which nothing wrote) nothing is launched or named: vLLM gets that op's q_payload and
    q_scales, and _fp4_indexer's route answers the call that follows from them."""
    step = _TAKEN.get(id(w))
    if step is None or step.key is None or step.is_prepared:
        return FallbackReason.OUT_OF_CONTRACT
    step.is_prepared = True
    handed = dsa_mid.prepared(w, index_q)
    if handed is not None:
        return handed
    call = _prep_operands(
        index_q, step.key, step.index_slots, step.weights, ind_cache, topk, step.weight_scale, step.scaled
    )
    if not step.one_tile:
        # several score tiles: the whole indexer or nothing (the fork asked that op), in a capture and outside
        left = decode_prep.deferred_prep(**call, whole_only=True)
        if left is None:
            raise RuntimeError(
                f"aklr: the DSA prologue answered the fork of a step of several index score tiles "
                f"({index_q.shape[0]} rows) and the _fp4_indexer route, which was to run its whole indexer, is "
                "not applied; AKLR_DISABLE=kimi_k3_dsa_prologue@1.0 leaves the prologue to vLLM"
            )
        return left[0], left[1]
    is_capturing = _capturing(index_q)
    if is_capturing:
        left = decode_prep.deferred_prep(**call)
        if left is not None:
            return left[0], left[1]
    prepared = decode_prep.kimi_k3_fp4_indexer_decode_prep(**call)
    if isinstance(prepared, FallbackReason):
        raise _stop("kimi_k3_fp4_indexer_decode_prep", prepared, KIMI_K3_FP4_INDEXER_DECODE_PREP, call)
    payload, scales, _ = prepared
    if not is_capturing:
        decode_prep.deferred_prep(**call, q_payload=payload, q_scales=scales)
    return payload, scales
