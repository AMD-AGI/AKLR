# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mono layer's api and its vLLM route.

The op's kernel waits inside itself on every other rank of the TP group, so a rank that serves a call while another
declines it leaves the first spinning until its wait gives up. Every decision here therefore reads only what is the
same on every rank: the layer's kind, the step's rows, whether a graph is being captured, and the dispatcher's
verdict, which the ranks agree on over the TP group at a key's first call. The kernel keeps its group's state (its
peer buffer) in its own sources (``runtime.py``), over torch.distributed's default group, which is vLLM's TP group
where the route serves; a wait past its deadline stops the launch on every rank. ``AKLR_DISABLE=
deepseek_v41_mono_layer@1.0`` hands every call to vLLM's runner.

Between two layers the op serves, the first leaves its MoE output as each rank's partial and the second sums it
(``out_partial`` / ``x_partial``), and on a step of one token tile the residual between them stays sharded by
columns (``shard_out`` / ``shard_in``): the group's last sum of the first runs inside the second. A layer leaves
partials only where vLLM hands its outputs to the next layer's call and nothing else (``link_layers``: no Engram
write, no captured hidden state, no hook between) and the next layer's call is one the op serves: the same step, a
layer that does not index, whose verdict the ranks agreed on at an earlier call.

On a step the token-parallel route runs (``tokpar.api``: 12 to 48 rows), every layer's call is that route's.

Where the DSpark draft captures a layer's input (``DeepseekV4Model._run_layers``), the layer's call takes the capture:
its launch writes the mean of the streams its attention seam reads (``aux``), in place of vLLM's post and mean between
the two layers' calls. vLLM links no layer to one whose input DSpark captures; where the captured call takes the
capture, the call before it leaves its MoE output as partials for it all the same, its FFN seam whole (the capture
reads every column of the streams).

vLLM keeps a dense MXFP8 linear's weight row-major for its mono decode and, where aiter has tuned GEMMs for its shape,
a copy in aiter's (16, 16) preshuffle (``weight_preshuffled``). A layer whose wqkv, wq_b and wo_b all have one hands
the op the copies (layout ``preshuffled``), which its launch reads faster; else the row-major weights."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.contract import DEEPSEEK_V41_MONO_LAYER
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import HC, HIDDEN, MAX_ROWS, SHARD_ROWS, TOPK

__all__ = ["deepseek_v41_mono_layer", "dense_linears", "layer_args", "preshuffled"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
# the dispatcher's agreed verdict by (device, rows, the layer's kind, capturing)
_VERDICTS: dict[tuple, FallbackReason | None] = {}
# unread operands by device: a comb [rows, HC, HC] for a layer without a post owed, whose caller passes the first
# pre-mix there, a layer without compressed rows' top-k and block table, and a call's aux without a capture
_UNREAD: dict[torch.device, dict[str, torch.Tensor]] = {}
# by vLLM runner: whether its next call leaves its MoE output as partials, and whether whole (for a call that takes a
# DSpark capture, which reads every column): ``_defers``', read by ``_forward``
_DEFERS: dict[int, tuple[bool, bool]] = {}
# by vLLM's mono decode layer (``MonoDecodeLayer``): the next layer, whose input DSpark captures and whose call takes
# the capture, during the layer's call (``_run_layers``; vLLM links no layer to it)
_CAPTURED: dict[int, object] = {}
# by device: the partials the last served call left, (out's address, rows, sharded residual)
_LEFT: dict[torch.device, tuple[int, int, bool]] = {}
# by device: the DSpark capture the next call takes (``_run_layers``): (aux, vLLM's model's mhc_post)
_AUX: dict[torch.device, tuple[torch.Tensor, object]] = {}
# by vLLM runner: the preshuffled wqkv, wq_b and wo_b of the layer whose call is next (``_defers``, read by
# ``_forward``), else None
_COPIES: dict[int, tuple[torch.Tensor, ...] | None] = {}
# vLLM's attention linears whose preshuffled copies the op reads: wqkv, wq_b and wo_b
_PRESHUFFLED = ("fused_wqa_wkv", "wq_b", "wo_b")
_MODEL = "vllm.models.deepseek_v41.amd.model.DeepseekV4Model"


@api(DEEPSEEK_V41_MONO_LAYER)
def deepseek_v41_mono_layer(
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
    x_partial=False,
    out_partial=False,
    shard_in=False,
    shard_out=False,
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


def _once(reason: str) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.info("aklr DeepSeek-V4.1 mono layer falls back: %s", reason)


def _unread(device: torch.device) -> dict[str, torch.Tensor]:
    if device not in _UNREAD:
        _UNREAD[device] = {
            "comb": torch.zeros(MAX_ROWS, HC, HC, dtype=torch.float32, device=device),
            "topk_indices": torch.full((MAX_ROWS, TOPK), -1, dtype=torch.int32, device=device),
            "comp_block_table": torch.zeros(1, 1, dtype=torch.int32, device=device),
            "aux": torch.empty(MAX_ROWS, HIDDEN, dtype=torch.bfloat16, device=device),
        }
    return _UNREAD[device]


def preshuffled(layer) -> tuple[torch.Tensor, ...] | None:
    """The layer's wqkv, wq_b and wo_b in aiter's (16, 16) preshuffle, the copies vLLM's MXFP8 linears keep for
    aiter's GEMMs (``weight_preshuffled``), else None where one has none."""
    copies = tuple(getattr(getattr(layer.attn, n), "weight_preshuffled", None) for n in _PRESHUFFLED)
    return None if any(c is None for c in copies) else copies


def dense_linears(attn, copies) -> tuple:
    """(layout, wqkv, wq_b, wo_b) a call hands the op: the preshuffled ``copies`` (``preshuffled``'s), else the
    row-major weights of vLLM's AttnWeights ``attn``."""
    if copies is None:
        return "moe_shuffled", attn.wqkv, attn.wq_b, attn.wo_b
    return ("preshuffled", *copies)


def _agreed(op, args, kwargs, key) -> FallbackReason | None:
    """The dispatcher's verdict on the call, the same on every rank of vLLM's TP group: None where every rank's serves
    it, else the reason of the first rank, in rank order, whose declines it. Agreed at a key's first call, which every
    rank reaches at the same point, and kept for its later calls, but for NOT_WARMED: a Point warms at its first eager
    call."""
    if key in _VERDICTS:
        return _VERDICTS[key]
    from vllm.distributed import get_tp_group

    served = op.serving(*args, **kwargs)
    local = served.value if isinstance(served, FallbackReason) else None
    group = get_tp_group().cpu_group
    reasons = [None] * dist.get_world_size(group)
    dist.all_gather_object(reasons, local, group=group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    if verdict is not FallbackReason.NOT_WARMED:
        _VERDICTS[key] = verdict
    return verdict


def _verdict(key) -> FallbackReason | None | bool:
    """The agreed verdict of a call's key, else of its eager form (a graph's calls run eagerly first, where they
    warm), else False: no call of either agreed on one yet."""
    eager = (*key[:-1], False)
    return _VERDICTS.get(key, _VERDICTS.get(eager, False))


@vllm_route(
    "vllm.models.deepseek_v41.amd.mono_decode.MonoDecodeLayer.__call__",
    "vllm.models.deepseek_v41.amd.mono_decode.MonoDecodeLayer._defers",
    versions=("0.35.0",),
)
def _defers(self, layer, runner, rows):
    """Records whether the layer's call (next, on ``runner``) leaves partials for the next layer's: where vLLM hands
    the next layer this one's outputs alone (``next_layer``), or the next takes a DSpark capture of them (whole,
    ``_CAPTURED``), on a step the next takes whole, and the op serves the next's call; and the layer's preshuffled
    linears. vLLM's own choice (a merged launch's) is then its ``_defers``'."""
    _COPIES[id(runner)] = preshuffled(layer)
    nxt, leaves, captured = self.next_layer, False, None
    if nxt is None:
        nxt = captured = _CAPTURED.get(id(self))
    if nxt is not None and not runner.merges(rows):
        from vllm.models.deepseek_v41.amd.mono_decode import _hooked

        mono = None if _hooked(layer, nxt) else nxt.mono
        if mono is not None and not mono.ffn_only:
            capturing = torch.cuda.is_current_stream_capturing()
            ratio = nxt.attn.compress_ratio
            layout = "moe_shuffled" if preshuffled(nxt) is None else "preshuffled"  # dense_linears'
            key = (
                runner.device,
                rows,
                ratio,
                True,
                runner.experts,
                runner.topk,
                runner.swa_width,
                captured is not None,
                layout,
                capturing,
            )
            if nxt.attn.indexer is not None:  # an index layer's call: its op's key (index_layer.api)
                op = "index" if nxt.attn.compressor is None else ("candidate", "compress_index")[ratio - 1]
                key = (op, runner.device, rows, True, layout, capturing)
            leaves = _verdict(key) is None and mono._whole_step(nxt, rows)[0] is None
    _DEFERS[id(runner)] = (leaves, captured is not None)
    return FallbackReason.OUT_OF_CONTRACT


def _settle_for_vllm(x, residual, shard) -> None:
    """The sums of a call's partials, in place, where a call the op does not serve takes them: x summed over the
    group, and a sharded residual's columns gathered from their owners."""
    from vllm.distributed import tensor_model_parallel_all_gather, tensor_model_parallel_all_reduce

    x.copy_(tensor_model_parallel_all_reduce(x))
    if shard:
        from vllm.distributed import get_tensor_model_parallel_rank

        span = HIDDEN // dist.get_world_size()
        own = residual[..., get_tensor_model_parallel_rank() * span :][..., :span].contiguous()
        residual.copy_(tensor_model_parallel_all_gather(own, dim=-1))


def _capture_for_vllm(capture, x, residual, post_mix, res_mix, fold) -> None:
    """vLLM's DSpark capture (``DeepseekV4Model._run_layers``'s) into the aux a call it does not serve was handed: the
    owed post's streams, then their mean."""
    aux, mhc_post = capture
    torch.mean(mhc_post(x, residual, post_mix, res_mix) if fold else residual, dim=1, out=aux)


def _out_of_contract(runner, select, outs, defer) -> str | None:
    """What of the call no contract states, the same on every rank."""
    if select is not None:
        return "an index source's selection between its launches"
    if outs is not None or defer or runner.pending:
        return "a merged launch's buffers"
    if runner.timeline or runner.generic:
        return "a timeline or generic runner"
    from vllm.distributed import get_tp_group

    if get_tp_group().world_size != dist.get_world_size():
        return "a TP group that is not the default group"
    return None


@vllm_route(
    "vllm.models.deepseek_v41.amd.mono_decode.MonoDecodeLayer.__call__",
    "vllm.models.deepseek_v41.amd.mono.runner.DSV41MonoLayer.forward",
    versions=("0.35.0",),
)
def _forward(
    self,
    w,
    x,
    residual,
    post_mix,
    res_mix,
    pre_mix,
    positions,
    slot_mapping,
    swa_cache,
    swa_indices,
    swa_lens,
    token_to_req,
    topk_indices=None,
    comp_cache=None,
    comp_block_table=None,
    outs=None,
    fold=True,
    select=None,
    defer=False,
):
    """A decode step's layer that does not index (the target's and the DSpark draft's) in one launch a rank, from
    vLLM's mono decode inputs: the step's rows of vLLM's SWA indices and top-k buffers, its caches as V4 records.
    Returns what vLLM's runner does: (out, residual, post_mix, res_mix, pre_mix), fresh tensors; out as this rank's
    partial, and the residual sharded, where ``_defers`` found the next layer's call takes them so."""
    rows, copies = x.shape[0], _COPIES.pop(id(self), None)
    leaves, whole = _DEFERS.pop(id(self), (False, False))
    left, capture = _LEFT.pop(x.device, None), _AUX.pop(x.device, None)
    from aklr.plugins.vllm.models.deepseek_v41.tokpar.api import serve as serve_token_parallel

    served = serve_token_parallel(self, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache,
                                  swa_indices, swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, outs,
                                  fold, select, capture, copies)  # fmt: skip
    if served is not None:  # a layer of a token-parallel step
        return served
    takes = left is not None and fold and left[:2] == (x.data_ptr(), rows)
    if left is not None and not takes:
        raise RuntimeError(
            "aklr DeepSeek-V4.1 mono layer: a layer left its MoE output as partials for a call that does not take "
            "them (AKLR_DISABLE=deepseek_v41_mono_layer@1.0 runs vLLM's runner)"
        )
    if capture is not None and select is not None:  # not the call ``_run_layers`` hands captures to
        _capture_for_vllm(capture, x, residual, post_mix, res_mix, fold)
        capture = None
    if select is not None and outs is None and not defer:
        from aklr.plugins.vllm.models.deepseek_v41.index_layer.api import serve

        reason = serve(self, w, select, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache,
                       swa_indices, swa_lens, token_to_req, comp_cache, comp_block_table, fold, _agreed,
                       left if takes else None, leaves, whole)  # fmt: skip
        if not isinstance(reason, FallbackReason):
            if leaves:
                _LEFT[x.device] = (reason[0].data_ptr(), rows, rows <= SHARD_ROWS and not whole)
            return reason
    reason = _serve(self, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
                    swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, outs, fold, select, defer,
                    left if takes else None, leaves, capture, copies, whole)  # fmt: skip
    if isinstance(reason, FallbackReason):
        if takes:
            _settle_for_vllm(x, residual, left[2])
        if capture is not None:
            _capture_for_vllm(capture, x, residual, post_mix, res_mix, fold)
    return reason


def layer_args(w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices, swa_lens,
               token_to_req, topk_indices, comp_cache, comp_block_table, fold, aux, copies, unread):  # fmt: skip
    """(args, kwargs) of a layer's call from vLLM's runner's inputs (``DSV41MonoLayer.forward``'s): its tensors in
    ``deepseek_v41_mono_layer``'s order, then aux (``unread``'s where ``aux`` is None: the call takes no capture) and
    comp_cache where the layer is compressed (else ``unread``'s top-k and block table stand for the unread ones), the
    ratio, fold and layout. ``copies``: the layer's preshuffled linears (``preshuffled``); ``unread``: the operands a
    call does not read ("comb", "topk_indices", "comp_block_table", "aux"), each of at least the call's rows."""
    rows, a = x.shape[0], w.attn
    heads, ratio = a.wq_b.shape[0] // 512, a.ratio
    layout, wqkv, wqb, wob = dense_linears(a, copies)
    if not fold and res_mix.dim() != 3:  # the first layer's: the first pre-mix stands for the unread mixes
        post_mix, res_mix = pre_mix.view(rows, HC, 1), unread["comb"][:rows]
    optional = {"aux": unread["aux"][:rows] if aux is None else aux}
    if ratio:
        optional["comp_cache"] = comp_cache.unsqueeze(2)
    else:
        topk_indices, comp_block_table = unread["topk_indices"], unread["comp_block_table"]
    args = (
        x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache.unsqueeze(2),
        swa_indices[:rows].view(rows, -1), swa_lens[:rows], token_to_req[:rows], topk_indices[:rows], comp_block_table,
        w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base, w.attn_norm,
        wqkv, a.wqkv_scale, a.q_norm, a.kv_norm, wqb, a.wq_b_scale, a.cos_sin, a.attn_sink[:heads],
        a.wo_a, a.wo_a_scale, wob, a.wo_b_scale,
        w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, w.ffn_norm,
        w.gate_w, w.bias, w.w13, w.w13_s, w.w2, w.w2_s, w.sgu, w.sgu_s, w.sw2, w.sw2_s,
    )  # fmt: skip
    return args, {**optional, "ratio": ratio, "fold": fold, "layout": layout}


def _serve(self, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices, swa_lens,
           token_to_req, topk_indices, comp_cache, comp_block_table, outs, fold, select, defer, left, leaves, capture,
           copies, whole):  # fmt: skip
    """``_forward``'s call served, else why not; ``left``: the partials x is, ``leaves``: whether out is left so
    (``whole``: its FFN seam unsharded), ``capture``: the DSpark capture it takes (``_AUX``'s), ``copies``: the
    layer's preshuffled linears."""
    why = _out_of_contract(self, select, outs, defer)
    if why is not None:
        _once(why)
        return FallbackReason.OUT_OF_CONTRACT
    rows = x.shape[0]
    if rows > MAX_ROWS:
        return FallbackReason.OUT_OF_CONTRACT
    args, kwargs = layer_args(w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache,
                              swa_indices, swa_lens, token_to_req, topk_indices, comp_cache, comp_block_table, fold,
                              None if capture is None else capture[0], copies, _unread(x.device))  # fmt: skip
    ratio, layout = kwargs["ratio"], kwargs["layout"]
    shard = rows <= SHARD_ROWS and not whole
    kwargs.update(
        {
            "x_partial": left is not None,
            "out_partial": leaves,
            "shard_in": left is not None and left[2],
            "shard_out": leaves and shard,
            "topk": self.topk,
            "tp_size": self.tp,
            "capture": capture is not None,
        }
    )
    capturing = torch.cuda.is_current_stream_capturing()
    key = (
        x.device,
        rows,
        ratio,
        fold,
        self.experts,
        self.topk,
        self.swa_width,
        capture is not None,
        layout,
        capturing,
    )
    reason = _agreed(deepseek_v41_mono_layer, args, kwargs, key)
    if reason is not None:
        _once(f"{rows} rows, ratio {ratio}, {self.experts} experts: {reason.value}")
        return reason
    served = deepseek_v41_mono_layer(*args, **kwargs)
    if isinstance(served, FallbackReason):
        raise RuntimeError(
            f"aklr DeepSeek-V4.1 mono layer: this rank's dispatcher declines ({served.value}) a call every TP rank's "
            "agreed to serve; the other ranks have launched it (AKLR_DISABLE=deepseek_v41_mono_layer@1.0 runs "
            "vLLM's runner)"
        )
    if leaves:
        _LEFT[x.device] = (served[0].data_ptr(), rows, shard)
    return served


def _takes_capture(layer, rows) -> bool:
    """Whether vLLM's call of ``layer`` on a step of ``rows`` reaches ``_forward`` as a layer that does not index (its
    mono decode's own test, ``MonoDecodeLayer.__call__``), where it takes a capture of its input."""
    mono = getattr(layer, "mono", None)
    return (
        mono is not None
        and not mono.ffn_only
        and layer.attn.indexer is None
        and getattr(layer, "engram", None) is None
        and mono._whole_step(layer, rows)[0] is None
    )


@vllm_route(f"{_MODEL}.forward", f"{_MODEL}._run_layers", versions=("0.35.0",))
def _run_layers(self, layer_ids, hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual,
                engram_hashes, engram_mask, full_num_tokens):  # fmt: skip
    """vLLM's loop over ``layer_ids``, but for a DSpark capture of a layer's input whose call reaches ``_forward``: that
    call takes it (``_AUX``), its launch writing it in place of vLLM's post and mean between the layers (a call the op
    does not serve makes vLLM's)."""
    captures = self.aux_hidden_state_layers
    if self.use_sequence_parallel or not any(i + 1 in captures and i + 1 in layer_ids for i in layer_ids):
        return FallbackReason.OUT_OF_CONTRACT
    aux_hidden_states, final_aux_recon, ran_layers, handed = [], None, False, None
    for idx in layer_ids:
        ran_layers = True
        captured = idx + 1 in captures and not (
            self.decoder_replay_layers is not None and idx + 1 == self.decoder_replay_start
        )
        takes = (
            captured and idx + 1 in layer_ids and _takes_capture(self.layers[idx + 1], hidden_states.shape[0])
        )
        mono = getattr(self.layers[idx], "mono", None)
        if takes and mono is not None:  # the call may leave its partials for the captured call (``_defers``)
            _CAPTURED[id(mono)] = self.layers[idx + 1]
        hidden_states, residual, post_mix, res_mix, pre_mix = self.layers[idx](
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            engram_hashes,
            engram_mask,
        )
        _CAPTURED.pop(id(mono), None)
        if handed is not None and _AUX.pop(handed[1].device, None) is not None:
            _capture_for_vllm(*handed)  # the call did not reach ``_forward`` (AKLR standing aside)
        handed = None
        if not captured:
            continue
        if takes:
            from aklr.plugins.vllm.models.deepseek_v41.step_prep.head_rows import capture_rows

            # inside vLLM's capture, its persistent rows of the capture (its copy into them is then of nothing)
            aux = capture_rows(
                self, len(aux_hidden_states), hidden_states.shape[0], residual.shape[-1], hidden_states
            )
            if aux is None:
                aux = hidden_states.new_empty(hidden_states.shape[0], residual.shape[-1])
            _AUX[hidden_states.device] = (aux, self.mhc_post)
            handed = ((aux, self.mhc_post), hidden_states, residual, post_mix, res_mix, True)
            aux_hidden_states.append(aux)
            continue
        from vllm.models.deepseek_v41.amd.mono_decode import flush

        flush()
        aux_recon = self.mhc_post(hidden_states, residual, post_mix, res_mix)
        aux_hidden_states.append(aux_recon.mean(dim=1))
        final_aux_recon = aux_recon
    return (
        hidden_states, residual, post_mix, res_mix, pre_mix, aux_hidden_states, final_aux_recon, ran_layers,
    )  # fmt: skip
