# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA layers on vLLM 0.35.0 (``KimiK3DSAAttention``: vLLM's generic ``MultiHeadLatentAttentionWrapper``
with a sparse indexer and an output gate), their attention output to o_proj's input.

Under decode context parallelism vLLM's MLA attention ends in its DCP combine with the value projection
(``MLADCPManager.v_up_proj_combine``, ``dcp_a2a_v_up_proj_lse_reduce``: below 8 rows it merges every rank's partial
latent first, then projects this rank's heads by W_UV; from 8 rows it projects every head first and merges the
values), and the wrapper then multiplies by sigmoid(g_proj(x)): on Kimi-K3.1's daily recipe a merge, a bmm, a
sigmoid and a mul a layer. ``gated_core`` runs the attention with the layer's combine merging the latent alone
(vLLM's merge, ``dcp_a2a_lse_reduce``, at every row count: the same sum as vLLM's projection-first one up to
rounding) for the length of the call, then ``kimi_k3_mla_vc_output_gate`` (the op of SGLang's and vLLM 0.34's
Kimi-K3 MLA routes): this rank's heads of W_UV and the gate in one launch. The route below runs it for the wrapper's
own forward; the layer route's DSA front calls it with its gate.

The op's kernel has a schedule for each row count its committed schemas hold for 12 heads of 128 values (1, 2, 4 ...
256); a step's rows (7 a request on the daily recipe, up to 21: from there the latent the merge moves costs more
than the launches the op saves) go to the smallest of them that holds them: the merge writes the first rows of a
latent of that many, the gate is copied into the first rows of one, and o_proj takes the first rows of the op's
output. Every row is its own: the rows past the step's are never read back. It serves inside FULL graph captures
only, where vLLM captures its uniform decode steps: a PIECEWISE graph runs vLLM's attention, and so the layer's
combine, in an eager break at replay, outside the graph, where the merge this route puts in for the call is gone. A
layer's first eager call at a count of rows (vLLM's warm-up pass in front of a capture) checks the op at its padded
rows on fresh operands against vLLM's projection and gate, which also warms the op's Point for the captures, and the
TP group agrees on the verdict: from 8 rows the merge it then runs is not the one vLLM's combine runs, so every rank
takes the same one. A capture asks the group nothing; a count of rows no eager call checked stays vLLM's. Each
distinct thing it does is logged once (``aklr DSA value projection + gate ...``).
``AKLR_DISABLE=kimi_k3_mla_vc_output_gate@1.0`` (the dispatcher declines every call) keeps vLLM's projection and
gate.

Past 21 rows, at the rows its committed schemas hold, ``gated_core`` runs the layer's combine itself as
``kimi_k3_dsa_dcp_combine_vup_gate``: every head's partial projected by W_UV, the values pushed to their rank and
merged, the gate, in one launch a rank, into the buffer vLLM's combine writes. It is a collective, its kernel waiting
inside itself on every other rank: the first eager call of a layout of the combine's operands (vLLM's warm-up pass in
front of a capture) runs vLLM's combine, then the op on the same operands beside it, the TP group agreeing on the
dispatcher's verdict, setting the kernel's group up and agreeing on the check (``aklr.plugins.vllm.ranks``); a capture
asks the group nothing and takes only a layout every rank checked. The kernel's FAILED word is checked after every
step. ``AKLR_DISABLE=kimi_k3_dsa_dcp_combine_vup_gate@1.0`` keeps vLLM's combine and gate there."""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.models.kimi_k3.api import kimi_k3_mla_vc_output_gate
from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_MLA_VC_OUTPUT_GATE
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.api import kimi_k3_dsa_dcp_combine_vup_gate
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.contract import KIMI_K3_DSA_DCP_COMBINE_VUP_GATE
from aklr.plugins.vllm.models.kimi_k3.mla_front.api import _step_seconds

__all__ = ["forget", "gated_core"]

_LOGGER = logging.getLogger(__name__)
_HEADS, _KV, _VALUE = 12, 512, 128
_GATE = _HEADS * _VALUE
# the op's contract holds its output to 40 dB of its reference; vLLM's projection and gate are a rounding apart
_MIN_DB = 40.0
# the most rows it takes: the merge it runs moves the 512-wide latent of every head, vLLM's from 8 rows the 128-wide
# values; on 8 MI355X in a graph, merge and op against vLLM's combine and gate: 7, 14, 21 rows 22.4 / 23.7 / 27.1 us
# against 30.9 / 27.1 / 29.1, 56 and 112 rows 44.8 / 67.0 against 30.7 / 40.0
_MAX_ROWS = 21
_SEEN: set[str] = set()
# every layer's operands of the op, or why it is never the op's, by id(wrapper)
_LAYERS: dict[int, Any] = {}
# the TP group's verdict on a layer's check at a padded count of rows, by (id(wrapper), padded rows)
_VERDICTS: dict[tuple[int, int], bool] = {}
_COMBINE_WHAT = "DSA combine + value projection + gate (kimi_k3_dsa_dcp_combine_vup_gate)"
_COMBINE_ID = KIMI_K3_DSA_DCP_COMBINE_VUP_GATE.contract_id
# the combine's verdicts: the dispatcher's, agreed over the group, by the call's layout (ranks.agreed); the check's,
# by (id(wrapper), the layout); its kernel's group state by (device, package) (ranks.group)
_COMBINE_AGREED: dict[tuple, Any] = {}
_COMBINE_CHECKED: dict[tuple, bool] = {}
_COMBINE_GROUPS: dict[tuple, Any] = {}


class _ValueGate(NamedTuple):
    """A layer's operands of the op that do not change from step to step."""

    # W_UV of every rank's heads [96, 512, 128], as vLLM hands it to its combine
    w_uv: torch.Tensor
    # this rank's heads of it [12, 512, 128], as vLLM's projection reads them
    heads: torch.Tensor
    # the same as the op takes them [12, 128, 512], dense: made once
    vc_weight: torch.Tensor
    # vLLM's combine with the value projection (a partial over its group and LSE base)
    combine: Any


def _once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr DSA value projection + gate %s", message)


def forget() -> None:
    """Forget what the routes agreed and set up in this process (every layer's operands and verdicts, the combine's
    verdicts, checks and group, the logged reasons): the next step agrees anew. For a model reloaded in the process
    and for tests, never under a running step."""
    ranks.forget(_COMBINE_GROUPS)
    for state in (_SEEN, _LAYERS, _VERDICTS, _COMBINE_AGREED, _COMBINE_CHECKED, _COMBINE_GROUPS):
        state.clear()


@functools.cache
def _sizes() -> tuple[int, ...]:
    """The rows the op's committed schemas serve at 12 heads of 128 values, ascending."""
    rows = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_MLA_VC_OUTPUT_GATE.op_package)):
        data = json.loads(path.read_text())
        axes = data.get("axes", {})
        if data.get("contract_id") == KIMI_K3_MLA_VC_OUTPUT_GATE.contract_id and (
            axes["n_heads"].get("value"),
            axes["v_head_dim"].get("value"),
        ) == (_HEADS, _VALUE):
            rows.update(w["axes"]["n_tokens"] for w in data["workloads"])
    return tuple(sorted(rows))


@functools.cache
def _combine_rows() -> frozenset[int]:
    """The rows kimi_k3_dsa_dcp_combine_vup_gate's committed schemas serve for 8 ranks' 96 heads."""
    rows = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_DSA_DCP_COMBINE_VUP_GATE.op_package)):
        data = json.loads(path.read_text())
        axes = data.get("axes", {})
        if data.get("contract_id") == _COMBINE_ID and axes["n_heads"].get("value") == _HEADS * 8:
            rows.update(w["axes"]["n_rows"] for w in data["workloads"])
    return frozenset(rows)


def _padded(rows: int) -> int | None:
    """The op's rows for a step of ``rows``: the fewest its schemas serve that hold them; None past ``_MAX_ROWS``."""
    if rows > _MAX_ROWS:
        return None
    return next((size for size in _sizes() if size >= rows), None)


def _layer(wrapper) -> _ValueGate | str:
    """The layer's operands of the op, or why it is never the op's: what does not change from step to step."""
    attn = getattr(wrapper, "mla_attn", None)
    combine = getattr(getattr(attn, "dcp_manager", None), "v_up_proj_combine", None)
    if (
        not isinstance(combine, functools.partial)
        or getattr(combine.func, "__name__", None) != "dcp_a2a_v_up_proj_lse_reduce"
        or combine.args
        or set(combine.keywords) != {"cp_group", "is_lse_base_on_e"}
    ):
        return f"its DCP combine is not vLLM's value projection with the merge ({combine!r})"
    group = combine.keywords["cp_group"]
    w_uv = getattr(attn, "W_UV_dcp", None)
    if (
        w_uv is None
        or tuple(w_uv.shape) != (_HEADS * group.world_size, _KV, _VALUE)
        or w_uv.dtype != torch.bfloat16
        or not w_uv.is_contiguous()
    ):
        return f"W_UV {None if w_uv is None else (tuple(w_uv.shape), w_uv.dtype, w_uv.stride())}"
    rank = group.rank_in_group
    heads = w_uv[rank * _HEADS : (rank + 1) * _HEADS]
    return _ValueGate(w_uv, heads, heads.transpose(1, 2).contiguous(), combine)


def _full_graph() -> bool:
    """Whether the capture under way is a FULL graph's. A PIECEWISE graph replays vLLM's attention in an eager break,
    outside the graph and after this call has put the layer's combine back, so the merge would not write the latent
    the captured op reads."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return (
        is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


def _db(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    """``ours``' signal-to-error ratio against ``theirs``, in dB."""
    error = (ours.float() - theirs.float()).square().sum().item()
    signal = theirs.float().square().sum().item()
    return float("inf") if error == 0 else 10 * torch.log10(torch.tensor(signal / error)).item()


def _worst(ours: torch.Tensor, theirs: torch.Tensor) -> tuple[int, float]:
    """The bf16 roundings (ulps) of ``ours``' element farthest from ``theirs``, and that element's size against its
    row's rms."""

    def ordered(t: torch.Tensor) -> torch.Tensor:
        bits = t.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    ulps = (ordered(ours) - ordered(theirs)).abs().flatten()
    at = int(ulps.argmax())
    rows = theirs.float().reshape(theirs.shape[0], -1)
    rms = rows[at // rows.shape[1]].square().mean().sqrt().item()
    return int(ulps[at]), rows.flatten()[at].abs().item() / rms if rms else 0.0


def _check(vg: _ValueGate, rows: int, seed: int) -> bool:
    """The op at ``rows`` (padded) on fresh operands against vLLM's projection and gate (which warms its Point for
    the captures), agreed over the TP group: True where every rank's passed."""
    generator = torch.Generator(device=vg.heads.device).manual_seed(seed)
    latent = torch.randn((rows, _HEADS, _KV), generator=generator, device=vg.heads.device).to(torch.bfloat16)
    gate = torch.randn((rows, _GATE), generator=generator, device=vg.heads.device).to(torch.bfloat16)
    ours = kimi_k3_mla_vc_output_gate(latent=latent, vc_weight=vg.vc_weight, gate=gate)
    if isinstance(ours, FallbackReason):
        ok, what = False, f"the dispatcher's verdict {ours.value}"
    else:
        core = latent.new_empty(rows, _GATE)
        torch.bmm(latent.transpose(0, 1), vg.heads, out=core.view(rows, _HEADS, _VALUE).transpose(0, 1))
        db = _db(ours, core * gate.sigmoid())
        ok, what = db >= _MIN_DB, f"{db:.1f} dB against vLLM's projection and gate"
    agreed = ranks.all_ranks(ok, vg.combine.keywords["cp_group"].cpu_group)
    _once(f"checked at {rows} rows: {what}; the TP group {'agrees' if agreed else 'declines'}")
    return agreed


class _Merge:
    """A layer's DCP combine for one call of vLLM's attention at a step of ``rows``: vLLM's merge of every rank's
    partial latent (``dcp_a2a_lse_reduce``) into the first rows of ``latent``, a latent of the op's ``size`` rows,
    the projection left to the op. A latent of another shape or dtype is the combine's own."""

    def __init__(self, vg: _ValueGate, rows: int, size: int):
        self.vg, self.rows, self.size, self.latent = vg, rows, size, None

    def __call__(self, cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=None, query_start_loc=None):
        from vllm.v1.attention.ops import dcp

        if (
            tuple(cp_attn_out.shape) != (self.rows, self.vg.w_uv.shape[0], _KV)
            or cp_attn_out.dtype != torch.bfloat16
        ):
            return self.vg.combine(
                cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=seq_lens, query_start_loc=query_start_loc
            )
        latent = cp_attn_out.new_empty(self.size, _HEADS, _KV)
        dcp.dcp_a2a_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            self.vg.combine.keywords["cp_group"],
            is_lse_base_on_e=self.vg.combine.keywords["is_lse_base_on_e"],
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            out=latent[: self.rows],
        )
        self.latent = latent
        return None


def _check_combine(vg: _ValueGate, args: tuple, kwargs: dict, key: tuple, theirs: torch.Tensor) -> bool:
    """kimi_k3_dsa_dcp_combine_vup_gate on the combine's own operands beside vLLM's combine and gate (``theirs``),
    every rank at the same point: the dispatcher's verdict agreed over the group, the kernel's group set up, the
    check agreed. True where every rank's passed."""
    rows, cp_group = args[0].shape[0], vg.combine.keywords["cp_group"]
    reason, package = ranks.agreed(kimi_k3_dsa_dcp_combine_vup_gate, args, kwargs, key, cp_group.cpu_group,
                                   _COMBINE_AGREED)  # fmt: skip
    if reason is not None:
        _once(f"combine stays vLLM's at {rows} rows: the dispatcher's verdict {reason.value}")
        return False
    group = ranks.group(args[0].device, package, _COMBINE_GROUPS, _COMBINE_WHAT, _COMBINE_ID)
    # the kernel keeps the heads of its group's rank, the combine those of its DCP rank: one group, one order
    if group is None or not ranks.all_ranks(group.rank == cp_group.rank_in_group, cp_group.cpu_group):
        _once(f"combine stays vLLM's at {rows} rows: the kernel's group is not the DCP group")
        return False
    # its waits give up no sooner than vLLM gives up on the step (a rank's host or GPU can stall a step that long), set
    # before the first launch builds the kernel with them
    group.wait_seconds = max(group.wait_seconds, _step_seconds())
    ours = ranks.served(kimi_k3_dsa_dcp_combine_vup_gate, args, {**kwargs, "out": torch.empty_like(theirs)},
                        _COMBINE_WHAT, _COMBINE_ID)  # fmt: skip
    # the op's contract holds its out to 40 dB of its reference, as K4's check above holds its own: vLLM's gate rounds
    # its sigmoid and its product to bf16 where the reference rounds once, about 51 dB apart, and a few of the largest
    # elements can land two roundings off, past what an element bound of bf16 roundings takes. NaN, or a row off by its
    # own size (about 25 dB at 336 rows), falls short
    db = _db(ours, theirs)
    agreed = ranks.all_ranks(db >= _MIN_DB, cp_group.cpu_group)
    ulps, size = _worst(ours, theirs)
    _once(
        f"combine checked at {rows} rows: {db:.1f} dB against vLLM's combine and gate, its farthest element {ulps} "
        f"bf16 roundings off at {size:.1f} times its row's rms; the TP group {'agrees' if agreed else 'declines'}"
    )
    return agreed


class _Combine:
    """A layer's DCP combine for one call of vLLM's attention at a step of ``rows`` past ``_MAX_ROWS``: inside a capture,
    at a layout of the combine's operands every rank checked, kimi_k3_dsa_dcp_combine_vup_gate with the layer's gate
    into vLLM's ``out`` (``served``); outside one, vLLM's combine, and at a layout's first call the op's check beside
    it. Any other call is the combine's own."""

    def __init__(self, wrapper, vg: _ValueGate, gate: torch.Tensor):
        self.key, self.vg, self.gate, self.served = id(wrapper), vg, gate, False

    def __call__(self, cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=None, query_start_loc=None):
        vg, rows = self.vg, self.gate.shape[0]
        call = self._call(cp_attn_out, cp_attn_lse, out, seq_lens, query_start_loc)
        if call is None:
            return vg.combine(
                cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=seq_lens, query_start_loc=query_start_loc
            )
        args, kwargs = call
        key = (self.key, ranks.layout(*args, kwargs["seq_lens"], kwargs["query_start_loc"]))
        if not torch.cuda.is_current_stream_capturing():
            vg.combine(
                cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=seq_lens, query_start_loc=query_start_loc
            )
            if key not in _COMBINE_CHECKED:
                _COMBINE_CHECKED[key] = _check_combine(vg, args, kwargs, key, out * self.gate.sigmoid())
            return None
        if not _COMBINE_CHECKED.get(key, False):
            _once(
                f"stays vLLM's at {rows} rows in a capture: no eager call checked the combine's operands so"
            )
            return vg.combine(
                cp_attn_out, cp_attn_lse, w_uv, out, seq_lens=seq_lens, query_start_loc=query_start_loc
            )
        ranks.served(
            kimi_k3_dsa_dcp_combine_vup_gate, args, {**kwargs, "out": out}, _COMBINE_WHAT, _COMBINE_ID
        )
        self.served = True
        _once(f"combines {rows} rows in a graph capture")
        return None

    def _call(self, cp_attn_out, cp_attn_lse, out, seq_lens, query_start_loc):
        """The op's (args, kwargs) for the combine's operands, every rank's alike, or None where they are not the
        op's (the same on every rank: shapes, dtypes). vLLM's MLA attention hands its DCP combine the layer's W_UV
        and the step's ``seq_lens`` and ``query_start_loc``, once a call; ``ROCMAiterMLASparseImpl``'s LSE is base
        e."""
        vg, rows = self.vg, self.gate.shape[0]
        if (
            tuple(cp_attn_out.shape) != (rows, vg.w_uv.shape[0], _KV)
            or cp_attn_out.dtype != torch.bfloat16
            or cp_attn_out.stride(2) != 1
            or tuple(cp_attn_lse.shape) != (rows, vg.w_uv.shape[0])
            or cp_attn_lse.dtype != torch.float32
            or tuple(out.shape) != (rows, _GATE)
            or not out.is_contiguous()
        ):
            return None
        part, lse, gate, lens, starts = ranks.aligned(
            cp_attn_out, cp_attn_lse.contiguous(), self.gate.contiguous(), seq_lens, query_start_loc
        )
        return (part, lse, vg.w_uv, gate), {
            "seq_lens": lens,
            "query_start_loc": starts,
            "tp_size": 8,
            "base_e": True,
        }


def gated_core(wrapper, gate: torch.Tensor, attend: Callable[[], torch.Tensor]) -> torch.Tensor:
    """o_proj's input [rows, 1536] of a DSA layer (``wrapper``, its ``MultiHeadLatentAttentionWrapper``) from its
    attention call ``attend()`` (vLLM's MLA attention, up to the combine with the value projection) and its gate
    logits ``gate`` [rows, 1536] (g_proj's output): inside a FULL graph's capture, at rows the layer was checked at,
    the merged latent through the op at its padded rows; else vLLM's own, ``attend() * gate.sigmoid()``. Every rank calls it at
    the same point. Past ``_MAX_ROWS``, at rows kimi_k3_dsa_dcp_combine_vup_gate serves, the layer's combine is the op's
    inside a capture (``_Combine``)."""
    rows = gate.shape[0]
    size = _padded(rows)
    combined = size is None and rows in _combine_rows()
    # the combine's op keeps one set of cross-card buffers a card: two micro-batches in flight would share them
    if combined and ranks.micro_batched():
        _once("combine stays vLLM's: the step runs as micro-batches")
        combined = False
    if size is None and not combined:
        return attend() * gate.sigmoid()
    key = id(wrapper)
    if key not in _LAYERS:
        _LAYERS[key] = _layer(wrapper)
        if isinstance(_LAYERS[key], str):
            _once(f"stays vLLM's on a layer: {_LAYERS[key]}")
    vg = _LAYERS[key]
    if isinstance(vg, str):
        return attend() * gate.sigmoid()
    if combined:
        manager = wrapper.mla_attn.dcp_manager
        combine = _Combine(wrapper, vg, gate)
        manager.v_up_proj_combine = combine
        try:
            core = attend()
        finally:
            manager.v_up_proj_combine = vg.combine
        return core if combine.served else core * gate.sigmoid()
    if not torch.cuda.is_current_stream_capturing():
        if (key, size) not in _VERDICTS:
            _VERDICTS[key, size] = _check(vg, size, seed=size)
        return attend() * gate.sigmoid()
    if not _full_graph():
        _once(f"stays vLLM's at {rows} rows in a capture that is not a FULL graph's")
        return attend() * gate.sigmoid()
    if not _VERDICTS.get((key, size), False):
        _once(f"stays vLLM's at {rows} rows in a capture: no eager call checked them or the check failed")
        return attend() * gate.sigmoid()
    manager = wrapper.mla_attn.dcp_manager
    merge = _Merge(vg, rows, size)
    manager.v_up_proj_combine = merge
    try:
        core = attend()
    finally:
        manager.v_up_proj_combine = vg.combine
    if merge.latent is None:
        _once(f"vLLM's attention of {rows} rows projected its latent itself: vLLM's gate after it")
        return core * gate.sigmoid()
    padded_gate = gate.new_empty(size, _GATE)
    padded_gate[:rows].copy_(gate)
    out = kimi_k3_mla_vc_output_gate(latent=merge.latent, vc_weight=vg.vc_weight, gate=padded_gate)
    if isinstance(out, FallbackReason):
        # the merge has run on every rank: this rank projects and gates the latent itself
        _once(
            f"declines {rows} rows in a capture ({out.value}): vLLM's projection and gate on the merged latent"
        )
        latent = merge.latent[:rows]
        torch.bmm(latent.transpose(0, 1), vg.heads, out=core.view(rows, _HEADS, _VALUE).transpose(0, 1))
        return core * gate.sigmoid()
    _once(f"serves {rows} rows in a graph capture")
    return out[:rows]


@vllm_route(
    "vllm.models.kimi_k3.amd.dsa.KimiK3DSAAttention.forward",
    "vllm.model_executor.layers.mla.MultiHeadLatentAttentionWrapper.forward",
    versions=("0.35.0", "0.36.0"),
)
def _forward(self, positions, hidden_states, llama_4_scaling=None, skip_o_proj=False):
    """A DSA layer's wrapper forward (sparse, with an output gate) at a count of rows the op serves: vLLM's forward
    up to its attention's output with its gate left out, then ``gated_core`` with g_proj's output, then o_proj where
    vLLM runs it. Every other call is vLLM's."""
    g_proj = getattr(self, "g_proj", None)
    if not getattr(self, "is_sparse", False) or g_proj is None or llama_4_scaling is not None:
        return FallbackReason.OUT_OF_CONTRACT
    rows = hidden_states.shape[0]
    if _padded(rows) is None and rows not in _combine_rows():
        return FallbackReason.NO_WORKLOAD

    def attend():
        self.g_proj = None
        try:
            return original(_forward)(self, positions, hidden_states, skip_o_proj=True)
        finally:
            self.g_proj = g_proj

    out = gated_core(self, g_proj(hidden_states)[0], attend)
    return out if skip_o_proj else self.o_proj(out)[0]
