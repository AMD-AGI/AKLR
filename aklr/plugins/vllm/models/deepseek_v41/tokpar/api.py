# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The token-parallel layers' api and their vLLM route.

vLLM's mono decode runs every rank's layers on every row of a step: at 48 rows (c8, DSpark k5) each rank repeats the
seams, norms and the attention front of all 48. On a step of 12 to 48 rows the route keeps the residual stream token
parallel instead, from the first layer to the last: rank r computes the seams of its own quarter of the rows, the
sublayers' sums are reduce-scattered to each row's owner, and the rows every rank needs inside a layer go between the
ranks inside its launches (``contract.py``). Between two layers each rank holds its own rows alone; what vLLM runs
there is row by row (the Engram layers' post and gate, the DSpark captures' post and mean, the last post, collapse
and norm), so its other rows carry what no row reads. After the model's last norm one launch gathers the hidden state
and the three captures (``deepseek_v41_row_gather``), and the step's output is vLLM's on every rank.

The route (``DeepseekV4Model.forward``) marks the step; the first layer's call (``serve``, through the mono layer's
route) decides it for the whole step, every layer or none: no layer can hand vLLM its rows halfway. It runs token
parallel where every layer of the model runs vLLM's mono decode on the step, both Engram layers' projections were the
engram_kv op's (whose kept outputs feed the gate every row), the DSpark draft captures three layers' inputs, and the
ranks agreed the dispatcher serves every kind of layer of the step and the gather (an index source's front and back
around vLLM's selection, which reads the front's normed input and qr on every row). Every decision reads only what is
the same on every rank: the model's configuration, the step's rows and metadata, the Engram op's agreed verdict, and
the dispatcher's verdicts, agreed over the TP group at a kind's first call. A graph keeps what its capture decided.
``AKLR_DISABLE=deepseek_v41_tokpar_layer@1.0`` (or the front's, the back's, the gather's) hands every step to vLLM."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.tokpar.contract import (
    DEEPSEEK_V41_ROW_GATHER,
    DEEPSEEK_V41_TOKPAR_BACK,
    DEEPSEEK_V41_TOKPAR_FRONT,
    DEEPSEEK_V41_TOKPAR_LAYER,
)
from aklr.plugins.vllm.models.deepseek_v41.tokpar.reference import (
    HC,
    HIDDEN,
    MAX_ROWS,
    MIN_ROWS,
    Q_RANK,
    SLABS,
)

__all__ = [
    "deepseek_v41_row_gather",
    "deepseek_v41_tokpar_back",
    "deepseek_v41_tokpar_front",
    "deepseek_v41_tokpar_layer",
    "serve",
]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_MODEL = "vllm.models.deepseek_v41.amd.model"
_WHAT = "DeepSeek-V4.1 token-parallel step"
TP = 4


@api(DEEPSEEK_V41_TOKPAR_LAYER)
def deepseek_v41_tokpar_layer(
    x,
    residual,
    post,
    comb,
    pre,
    positions,
    slots,
    swa_cache,  # written in place
    window_slots,
    window_lens,
    token_to_req,
    topk_indices,
    comp_block_table,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    wqkv,
    wqkv_scale,
    q_norm_weight,
    kv_norm_weight,
    wqb,
    wqb_scale,
    cos_sin,
    sink,
    woa,
    woa_scale,
    wob,
    wob_scale,
    ffn_hc_fn,
    ffn_hc_scale,
    ffn_hc_base,
    ffn_norm_weight,
    router_weight,
    correction_bias,
    w13,
    w13_scale,
    w2,
    w2_scale,
    shared_gate_up,
    shared_gate_up_scale,
    shared_down,
    shared_down_scale,
    comp_cache=None,
    aux=None,  # written in place
    ratio=2,
    fold=True,
    topk=6,
    tp_size=4,
    capture=False,
    layout="row_major",
    out=None,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
): ...


@api(DEEPSEEK_V41_TOKPAR_FRONT)
def deepseek_v41_tokpar_front(
    x,
    residual,
    post,
    comb,
    pre,
    positions,
    slots,
    swa_cache,  # written in place
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    wqkv,
    wqkv_scale,
    q_norm_weight,
    kv_norm_weight,
    cos_sin,
    fold=True,
    tp_size=4,
    layout="row_major",
    residual_mid=None,
    post_mid=None,
    comb_mid=None,
    pre_mid=None,
    normed=None,
    qr=None,
): ...


@api(DEEPSEEK_V41_TOKPAR_BACK)
def deepseek_v41_tokpar_back(
    qr,
    residual_mid,
    post_mid,
    comb_mid,
    pre_mid,
    positions,
    slots,
    window_slots,
    window_lens,
    token_to_req,
    wqb,
    wqb_scale,
    cos_sin,
    sink,
    woa,
    woa_scale,
    wob,
    wob_scale,
    ffn_hc_fn,
    ffn_hc_scale,
    ffn_hc_base,
    ffn_norm_weight,
    router_weight,
    correction_bias,
    w13,
    w13_scale,
    w2,
    w2_scale,
    shared_gate_up,
    shared_gate_up_scale,
    shared_down,
    shared_down_scale,
    swa_cache,
    topk_indices,
    comp_cache,
    comp_block_table,
    ratio=2,
    topk=6,
    tp_size=4,
    layout="row_major",
    out=None,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
): ...


@api(DEEPSEEK_V41_ROW_GATHER)
def deepseek_v41_row_gather(hidden, aux_0, aux_1, aux_2, tp_size=4, rows=None): ...


# the layer op's tensors in its positional order (``mono_layer.api.layer_args``'), by which a call's are named
_LAYER_PARAMS = tuple(inspect.signature(deepseek_v41_tokpar_layer).parameters)
_FRONT_INPUTS = tuple(DEEPSEEK_V41_TOKPAR_FRONT.inputs)
_FRONT_OUTPUTS = tuple(DEEPSEEK_V41_TOKPAR_FRONT.outputs)
# the back's hand-offs from the front: qr and the seam's streams and mixes
_HAND_OFFS = tuple(n for n in DEEPSEEK_V41_TOKPAR_BACK.inputs if n in DEEPSEEK_V41_TOKPAR_FRONT.outputs)
_BACK_INPUTS = tuple(n for n in DEEPSEEK_V41_TOKPAR_BACK.inputs if n not in _HAND_OFFS)
# a launch's kind -> its op (by its name here) and contract
_OPS = {
    "layer": ("deepseek_v41_tokpar_layer", DEEPSEEK_V41_TOKPAR_LAYER.contract_id),
    "front": ("deepseek_v41_tokpar_front", DEEPSEEK_V41_TOKPAR_FRONT.contract_id),
    "back": ("deepseek_v41_tokpar_back", DEEPSEEK_V41_TOKPAR_BACK.contract_id),
    "gather": ("deepseek_v41_row_gather", DEEPSEEK_V41_ROW_GATHER.contract_id),
}


@dataclass
class _Step:
    """A target step in progress: its model and rows; whether it runs token parallel (None: not decided yet, at its
    first layer's call) and the layers served so far."""

    model: object
    rows: int
    active: bool | None = None
    served: int = 0


# the target step in progress on a device
_STEPS: dict[torch.device, _Step] = {}
# the ranks' agreed verdicts (``ranks.agreed``'s) by a launch's kind
_VERDICTS: dict[tuple, tuple] = {}
# the row gather's group state by (device, package)
_GROUPS: dict = {}
# by (device, rows): the operands no launch reads (``mono_layer.api.layer_args``'), by (device, rows, "stand-ins"):
# the stand-ins of a layer's stream and hand-offs for its kind's verdict
_BUFFERS: dict[tuple, dict[str, torch.Tensor]] = {}


def _once(reason: str, level: int = logging.INFO) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.log(level, "aklr %s: %s", _WHAT, reason)


def _unread(device: torch.device, rows: int) -> dict[str, torch.Tensor]:
    if (device, rows) not in _BUFFERS:
        _BUFFERS[device, rows] = {
            "comb": torch.zeros(rows, HC, HC, dtype=torch.float32, device=device),
            "topk_indices": torch.full((rows, 512), -1, dtype=torch.int32, device=device),
            "comp_block_table": torch.zeros(1, 1, dtype=torch.int32, device=device),
            "aux": torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=device),
        }
    return _BUFFERS[device, rows]


def _stand_ins(device: torch.device, rows: int) -> dict[str, torch.Tensor]:
    if (device, rows, "stand-ins") not in _BUFFERS:
        bf, f32 = torch.bfloat16, torch.float32
        shapes = {
            "x": ((rows, HIDDEN), bf),
            "residual": ((rows, HC, HIDDEN), bf),
            "post": ((rows, HC, 1), f32),
            "comb": ((rows, HC, HC), f32),
            "pre": ((rows, HC), f32),
            "capture": ((rows, HIDDEN), bf),
            "qr": ((rows, Q_RANK), bf),
            "residual_mid": ((rows, HC, HIDDEN), bf),
            "post_mid": ((rows, HC), f32),
            "comb_mid": ((rows, HC, HC), f32),
            "pre_mid": ((rows, HC), f32),
        }
        _BUFFERS[device, rows, "stand-ins"] = {
            n: torch.zeros(shape, dtype=dtype, device=device) for n, (shape, dtype) in shapes.items()
        }
    return _BUFFERS[device, rows, "stand-ins"]


def _call(runner, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
          swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, fold, aux, copies):  # fmt: skip
    """A layer's tensors and attrs by the layer op's names, from vLLM's runner's inputs (``layer_args``')."""
    from aklr.plugins.vllm.models.deepseek_v41.mono_layer.api import layer_args

    args, call = layer_args(w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache,
                            swa_indices, swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, fold, aux,
                            copies, _unread(x.device, x.shape[0]))  # fmt: skip
    return {**dict(zip(_LAYER_PARAMS, args, strict=False)), **call, "topk": runner.topk, "tp_size": runner.tp}


def _layer(call, runner, capture):
    """A layer that does not index: (its kind, its op's call)."""
    rows, capturing = call["x"].shape[0], torch.cuda.is_current_stream_capturing()
    kind = ("layer", call["x"].device, rows, call["ratio"], call["fold"], runner.experts, runner.topk,
            runner.swa_width, capture, call["layout"], capturing)  # fmt: skip
    return kind, {**call, "capture": capture}


def _front(call):
    """An index source's front: (its kind, its op's call)."""
    capturing = torch.cuda.is_current_stream_capturing()
    kind = ("front", call["x"].device, call["x"].shape[0], call["fold"], call["layout"], capturing)
    front = {n: call[n] for n in _FRONT_INPUTS}
    return kind, {**front, "fold": call["fold"], "tp_size": call["tp_size"], "layout": call["layout"]}


def _back(call, hand_offs):
    """An index source's back on the front's ``hand_offs``: (its kind, its op's call)."""
    capturing = torch.cuda.is_current_stream_capturing()
    kind = (
        "back",
        call["x"].device,
        call["x"].shape[0],
        call["ratio"],
        call["topk"],
        call["layout"],
        capturing,
    )
    back = {n: call[n] for n in _BACK_INPUTS}
    attrs = {n: call[n] for n in ("ratio", "topk", "tp_size", "layout")}
    return kind, {**back, **hand_offs, **attrs}


def _captures(model, idx) -> bool:
    """Whether layer ``idx``'s call takes a DSpark capture of its input (the mono layer's ``_run_layers`` route hands
    it one: a layer captured, not the first of a run of layers, no index, no Engram write)."""
    layer = model.layers[idx]
    first = idx == model.start_layer or (
        model.decoder_replay_layers is not None and idx == model.decoder_replay_start
    )
    return (
        idx in model.aux_hidden_state_layers
        and not first
        and layer.attn.indexer is None
        and getattr(layer, "engram", None) is None
    )


def _kinds(model, runner, rows, positions):
    """Every launch of the step's layers, as its first layer's call sees them: (layer index, kind, op's call), each
    layer's weights, caches and metadata vLLM's, its stream and hand-offs stand-ins."""
    from vllm.models.deepseek_v41.amd.mono_decode import _record_view

    from aklr.plugins.vllm.models.deepseek_v41.mono_layer.api import preshuffled

    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        mono, attn = layer.mono, layer.attn
        _, swa, comp = mono._whole_step(layer, rows)
        w = mono.weights(layer)
        stand_in = _stand_ins(positions.device, rows)
        first = idx == model.start_layer
        pre = runner.first_pre_mix(rows) if first else stand_in["pre"]
        post, comb = (pre, pre) if first else (stand_in["post"], stand_in["comb"])
        ratio = attn.compress_ratio
        topk, comp_cache, table = None, None, None
        if ratio:
            topk = attn.topk_indices_buffer
            comp_cache = _record_view(attn._compressed_kv_cache(), comp.block_size // ratio)
            table = comp.block_table
        capture = _captures(model, idx)
        call = _call(
            runner, w, stand_in["x"], stand_in["residual"], post, comb, pre, positions, swa.slot_mapping,
            _record_view(attn.swa_cache_layer.kv_cache, swa.block_size), swa.decode_swa_indices, swa.decode_swa_lens,
            swa.token_to_req_indices, topk, comp_cache, table, not first and getattr(layer, "engram", None) is None,
            stand_in["capture"] if capture else None, preshuffled(layer),
        )  # fmt: skip
        if attn.indexer is None:
            yield (idx, *_layer(call, runner, capture))
        else:
            yield (idx, *_front(call))
            yield (idx, *_back(call, {n: stand_in[n] for n in _HAND_OFFS}))


def _step_out_of_contract(model, runner, x, outs) -> str | None:
    """What of the step, or of its first layer's call, no contract or route here states, the same on every rank."""
    from vllm.distributed import get_tp_group

    from aklr.plugins.vllm.models.deepseek_v41.engram_kv.api import kept

    rows = x.shape[0]
    if runner.timeline or runner.generic or runner.pending or outs is not None or runner.tp != TP:
        return "a timeline, generic or merged runner, or a TP group of other than four"
    if get_tp_group().world_size != torch.distributed.get_world_size():
        return "a TP group that is not the default group"
    replay = model.decoder_replay_layers
    if replay is not None and replay.uses_replay_batch():
        return "a replay batch of the layers past the cut"
    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        mono = getattr(layer, "mono", None)
        if mono is None or mono.ffn_only or mono.draft or mono._whole_step(layer, rows)[0] is not None:
            return f"layer {idx} is not vLLM's mono decode's on the step"
        engram = getattr(layer, "engram", None)
        if engram is not None and not kept(engram, rows):
            return f"layer {idx}'s Engram projection is not engram_kv's on the step"
    return None


def _agreed(kind, call, cpu_group):
    name, _ = _OPS[kind[0]]
    return ranks.agreed(globals()[name], (), call, kind, cpu_group, _VERDICTS)


def _agreed_kinds(model, runner, rows, positions) -> str | None:
    """Why the step stays vLLM's, else None: the ranks agreed the dispatcher serves every launch of the step's layers
    and the gather, whose group is set up."""
    from vllm.distributed import get_tp_group

    cpu_group = get_tp_group().cpu_group
    for idx, kind, call in _kinds(model, runner, rows, positions):
        verdict, _ = _agreed(kind, call, cpu_group)
        if verdict is not None:
            return f"layer {idx}'s {kind[0]}: {verdict.value}"
    device, capturing = positions.device, torch.cuda.is_current_stream_capturing()
    stand_in = _unread(device, rows)["aux"]
    gather = dict(zip(("hidden", "aux_0", "aux_1", "aux_2"), (stand_in,) * SLABS, strict=True))
    verdict, package = _agreed(("gather", device, rows, capturing), {**gather, "tp_size": TP}, cpu_group)
    if verdict is not None:
        return f"the row gather: {verdict.value}"
    if (device, package) not in _GROUPS and capturing:
        return "the row gather's group first reached in a graph capture"
    if ranks.group(device, package, _GROUPS, _WHAT, DEEPSEEK_V41_ROW_GATHER.contract_id) is None:
        return "the row gather's peer memory could not be set up"
    return None


def _decide(step, runner, x, positions, outs) -> bool:
    """Whether the step runs token parallel, decided at its first layer's call."""
    why = _step_out_of_contract(step.model, runner, x, outs)
    why = why or _agreed_kinds(step.model, runner, step.rows, positions)
    if why is not None:
        _once(f"{step.rows} rows stay vLLM's: {why}")
        return False
    # a warning, so that the line shows at any vLLM log level: once a row count
    _once(f"runs steps of {step.rows} rows token parallel", logging.WARNING)
    return True


def _served(kind, call, cpu_group):
    """The op's outputs on a launch of a token-parallel step, whose kind's verdict every rank agreed on at the step's
    first layer's call."""
    verdict, _ = _agreed(kind, call, cpu_group)
    if verdict is not None:
        raise RuntimeError(
            f"aklr {_WHAT}: a launch of the step declines ({verdict.value}) after its first layer's"
        )
    name, contract_id = _OPS[kind[0]]
    return ranks.served(globals()[name], (), call, _WHAT, contract_id)


def serve(runner, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
          swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, outs, fold, select, capture, copies):  # fmt: skip
    """A layer's call (``DSV41MonoLayer.forward``'s, through the mono layer's route) on a token-parallel step:
    vLLM's runner's outputs (out, residual, post_mix, res_mix, pre_mix), each rank's own rows written; None where no
    such step is in progress (the mono layer's route goes on). The step's first layer's call decides it. ``select``:
    an index source's selection, between its front and back; ``capture``: the DSpark capture the call takes (aux,
    vLLM's post); ``copies``: the layer's preshuffled linears."""
    step = _STEPS.get(x.device)
    if step is None or step.active is False:
        return None
    if step.active is None:
        step.active = _decide(step, runner, x, positions, outs)
        if not step.active:
            return None
    from vllm.distributed import get_tp_group

    cpu_group = get_tp_group().cpu_group
    call = _call(runner, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
                 swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, fold,
                 None if capture is None else capture[0], copies)  # fmt: skip
    step.served += 1
    if select is None:
        return _served(*_layer(call, runner, capture is not None), cpu_group)
    front = dict(zip(_FRONT_OUTPUTS, _served(*_front(call), cpu_group), strict=True))
    select(front["normed"], front["qr"])
    return _served(*_back(call, {n: front[n] for n in _HAND_OFFS}), cpu_group)


@vllm_route(
    f"{_MODEL}.DeepseekV41LLMForCausalLM.forward", f"{_MODEL}.DeepseekV4Model.forward", versions=("0.35.0",)
)
def _forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None, lookback_token_ids=None):
    """vLLM's model forward, on a step its first layer's call runs token parallel (``serve``) followed by the gather
    of the step's hidden state and the DSpark draft's captures, each rank's own rows put on every rank."""
    rows = positions.shape[0]
    if (
        not MIN_ROWS <= rows <= MAX_ROWS
        or rows % TP
        or self.start_layer != 0
        or self.end_layer != len(self.layers)
        or self.use_sequence_parallel
        or self._mtp_hidden_buffer is not None
        or len(self.aux_hidden_state_layers) != SLABS - 1
    ):
        return FallbackReason.OUT_OF_CONTRACT
    device = positions.device
    step = _STEPS[device] = _Step(self, rows)
    try:
        result = original(_forward)(self, input_ids, positions, intermediate_tensors, inputs_embeds,
                                    lookback_token_ids)  # fmt: skip
    finally:
        del _STEPS[device]
    if not step.active:
        return result
    layers = self.end_layer - self.start_layer
    if step.served != layers:
        raise RuntimeError(f"aklr {_WHAT}: {step.served} of the step's {layers} layers ran token parallel")
    hidden, aux = result
    gathered = ranks.served(deepseek_v41_row_gather, (hidden, *aux), {"tp_size": TP}, _WHAT,
                            DEEPSEEK_V41_ROW_GATHER.contract_id)  # fmt: skip
    return gathered[0], list(gathered[1:])
