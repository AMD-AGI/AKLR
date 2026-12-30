# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The decode glue front's api and the glue's setup route.

vLLM's ``M3Glue`` takes a MoE layer's half on the decode glue only for the row counts its ``DecodeGlue`` was set up
for: every count to 256 where aiter has the fused all-reduce + RMSNorm + MoE route, else its FlyDSL kernel's 24-192.
The setup route (``_setup``, on ``DecodeGlue.setup``) gives the glue every count to 256 where this op serves on every
rank, and the post-MoE norm the glue's counts where it serves on every rank, each op claimed apart, their groups' peer
memory set up over vLLM's TP group there, collectively, outside any capture; else vLLM's own setup runs. The MoE
half's route (``minimax_m3.moe_half``, on ``DecodeGlue.run``) then calls this op in place of the glue's launch and the
post-MoE norm in place of ``_post_moe``, each at the counts claimed for it.

The kernels' launch tags (``colors``, an int32 a launch) allow 2**31 launches on a group before a reset (the limit of
aiter's own comm). vLLM's epoch reset (``_reset_epoch``) clears these groups on vLLM's cadence; a direct caller of the
ops, outside vLLM, calls the kernel package's ``runtime.reset`` on the group at least that often."""

from __future__ import annotations

import importlib
import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.minimax_m3.glue_front.contract import MINIMAX_M3_GLUE_FRONT
from aklr.plugins.vllm.models.minimax_m3.post_moe.api import minimax_m3_post_moe_norm
from aklr.plugins.vllm.models.minimax_m3.post_moe.contract import MINIMAX_M3_POST_MOE_NORM

__all__ = ["MAX_ROWS", "front", "minimax_m3_glue_front", "post_moe"]

_LOGGER = logging.getLogger(__name__)
# vLLM 0.36.0's glue carry (``Mxfp8Carry``) holds the rows' MXFP8 values and scales and the local residual; 0.35.0's
# also took the step's rows
_VERSIONS = ("0.36.0",)
_WHAT = "MiniMax-M3 decode glue"
MAX_ROWS = 256  # vLLM's glue's widths with aiter's fused op (its AITER_MAX_ROWS)


@api(MINIMAX_M3_GLUE_FRONT)
def minimax_m3_glue_front(
    part,
    residual,
    norm_weight,
    router_weight,
    correction_bias,
    tp_size=4,
    eps=1e-6,
    routed_scaling_factor=2.0,
    residual_out=None,
    normed=None,
    x_q=None,
    x_scale=None,
    topk_ids=None,
    topk_weights=None,
    sorted_ids=None,
    sorted_weights=None,
    sorted_expert_ids=None,
    num_valid_ids=None,
    moe_buf=None,
): ...


def front_args(b, part, residual, norm_weight, router_weight, bias):
    """The front op's call on a glue width's buffers ``b`` (vLLM's ``_Width``), its outputs the glue's own."""
    kwargs = dict(
        residual_out=b.res_out,
        normed=b.xn,
        x_q=b.xq,
        x_scale=b.xsc,
        topk_ids=b.ids,
        topk_weights=b.w,
        sorted_ids=b.sids,
        sorted_weights=b.sw,
        sorted_expert_ids=b.seids,
        num_valid_ids=b.nv,
        moe_buf=b.moe_buf,
    )
    return (part, residual, norm_weight, router_weight, bias), kwargs


def _serves(op, args, kwargs) -> tuple[bool, str | None]:
    """Whether ``op``'s dispatcher serves the call on this rank, and its kernel's package."""
    serving = op.serving(*args, **kwargs)
    if isinstance(serving, FallbackReason):
        return False, None
    return True, serving.misc["module_name"].rpartition(".")[0]


@vllm_route(
    "vllm.models.minimax_m3.amd.glue.runtime.M3Glue._setup_decode",
    "vllm.models.minimax_m3.amd.glue.decode.DecodeGlue.setup",
    versions=_VERSIONS,
)
def _setup(self) -> None:
    """``DecodeGlue.setup`` (collective): vLLM's own setup, then, where aiter has no fused front op (vLLM's glue then
    takes only its FlyDSL kernel's widths, 24-192) and the shared expert does not run inside aiter's MoE launches, the
    widths to 256 on which each op serves on every rank: this op's (the glue takes them all, its buffers made for the
    widths it had none for), and the post-MoE norm's among the glue's widths. Each op is claimed apart: one that serves
    no width (its rows not past the bar there) leaves the other its own. The groups of the kernels the remaining
    widths serve with are set up over vLLM's TP group, and each op launched at each of its widths outside any capture
    (it compiles the kernel's variants and makes each group's buffers). ``_aklr_front`` and ``_aklr_post`` hold the
    widths for the MoE half's route, ``_aklr_states`` the groups for the epoch reset's. The sweep asks each op's
    dispatcher at every width from 1 to 256 (``op.serving``), which counts a declined lookup as a call does: with
    ``AKLR_EXPORT`` the declined widths are in the exported counts, once, and under ``AKLR_TRACE=op`` in the trace."""
    original(_setup)(self)
    self._aklr_front = self._aklr_post = frozenset()
    self._aklr_states = {}
    # aiter's own fused op, or the shared expert run inside aiter's MoE launches (the MoE half's route declines then,
    # and vLLM's launch runs at every width: it has no kernel at one that vLLM's glue was not set up for): vLLM's glue
    # as it is
    if self.fused is not None or self.shared_inter:
        return
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    cpu, device = tp.cpu_group, self.device
    h = self.bufs[next(iter(self.bufs))].xn.shape[1] if self.bufs else 6144
    zeros_h = torch.zeros(MAX_ROWS, h, dtype=torch.bfloat16, device=device)
    norm_w = torch.zeros(h, dtype=torch.bfloat16, device=device)
    router_w = torch.zeros(128, h, dtype=torch.float32, device=device)
    bias = torch.zeros(128, dtype=torch.float32, device=device)
    full = self._alloc(MAX_ROWS)
    views = {s: self._view(full, s) for s in range(1, MAX_ROWS + 1) if s not in self.bufs}
    # the widths this rank's dispatchers serve, each with its kernel's package
    local_front, local_post = {}, {}
    for s in range(1, MAX_ROWS + 1):
        b = views.get(s) or self.bufs[s]
        args, kwargs = front_args(b, zeros_h[:s], zeros_h[:s], norm_w, router_w, bias)
        ok, package = _serves(minimax_m3_glue_front, args, kwargs)
        if ok:
            local_front[s] = package
        ok, package = _serves(minimax_m3_post_moe_norm, (zeros_h[:s], zeros_h[:s], norm_w), {})
        if ok:
            local_post[s] = package
    every = [None] * tp.world_size
    torch.distributed.all_gather_object(every, (local_front, local_post), group=cpu)
    fronts = set.intersection(*(set(f) for f, _ in every))
    # the post-MoE norm at the glue's widths only: vLLM's own and this op's
    posts = set.intersection(*(set(p) for _, p in every)) & (set(self.widths) | fronts)
    # the packages the widths left serve with, per rank: a package none of them uses gets no warm launch below, so its
    # group has no peer table for the watch to read
    used = [sorted({f[s] for s in fronts} | {p[s] for s in posts}) for f, p in every]
    if not (fronts or posts) or any(u != used[0] for u in used):
        _LOGGER.info("%s: the ops serve no width on every rank; vLLM's glue as it is", _WHAT)
        return
    states = {}
    for package in used[0]:
        runtime = importlib.import_module(f"{package}.runtime")
        states[package] = runtime.setup(cpu, tp.rank_in_group, tp.world_size, device)
    if not ranks.all_ranks(all(s is not None for s in states.values()), cpu):
        _LOGGER.warning(
            "%s: an op's peer memory could not be set up on every rank; vLLM's glue as it is", _WHAT
        )
        return
    for s in sorted(fronts | posts):  # collective: every rank, the same widths in the same order
        b = views.get(s) or self.bufs[s]
        if s in fronts:
            args, kwargs = front_args(b, zeros_h[:s], zeros_h[:s], norm_w, router_w, bias)
            ranks.served(minimax_m3_glue_front, args, kwargs, _WHAT, MINIMAX_M3_GLUE_FRONT.contract_id)
        if s in posts:
            post = (zeros_h[:s], zeros_h[:s], norm_w)
            ranks.served(minimax_m3_post_moe_norm, post, {}, _WHAT, MINIMAX_M3_POST_MOE_NORM.contract_id)
    torch.accelerator.synchronize()
    for state in states.values():
        ranks.watch(state, _WHAT, MINIMAX_M3_GLUE_FRONT.contract_id)
    self.bufs.update({s: views[s] for s in fronts if s in views})
    self.widths = tuple(sorted(set(self.widths) | fronts))
    self._aklr_front, self._aklr_post = frozenset(fronts), frozenset(posts)
    self._aklr_states = states
    _LOGGER.info(
        "%s: AKLR's front op at %d widths %s, the post-MoE norm at %d widths %s",
        _WHAT,
        len(fronts),
        _spans(fronts),
        len(posts),
        _spans(posts),
    )


@vllm_route(
    "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.output_step",
    "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.reset_epoch",
    versions=_VERSIONS,
)
def _reset_epoch(self) -> None:
    """``M3Glue.reset_epoch`` (collective, between steps, every few thousand): vLLM's own reset of its glue, then the
    groups of the ops ``_setup`` claimed widths for cleared as aiter's own ``reset`` clears them (vLLM resets aiter's
    fused ops there too), so that their launch colours never run past the 2^31 launches the kernels' tags allow."""
    original(_reset_epoch)(self)
    for package, state in getattr(self.decode, "_aklr_states", {}).items():
        importlib.import_module(f"{package}.runtime").reset(state)


def _spans(widths) -> str:
    """``widths`` as runs: 1-16,24-256."""
    runs, ordered = [], sorted(widths)
    for s in ordered:
        if runs and s == runs[-1][1] + 1:
            runs[-1][1] = s
        else:
            runs.append([s, s])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in runs) or "none"


def front(glue, layer, part, residual):
    """The glue's launch (``DecodeGlue.launch``) as this op, at a width ``_setup`` claimed for it: the width's
    buffers, the fields vLLM's launch writes written as its fused path writes them (moe_buf zeroed); None, before
    launching anything, at any other width (vLLM's launch runs). Never a FallbackReason: a decline at a claimed width
    raises."""
    if part.shape[0] not in getattr(glue, "_aklr_front", ()):
        return None
    b = glue.bufs[part.shape[0]]
    moe, norm = layer.block_sparse_moe, layer.post_attention_layernorm
    args, kwargs = front_args(
        b,
        *ranks.aligned(
            part.contiguous(),
            residual.contiguous(),
            norm.weight,
            moe.gate.weight,
            moe.e_score_correction_bias,
        ),
    )
    out = minimax_m3_glue_front(*args, **kwargs)
    # every rank agreed to serve this width at setup: a decline now is a bug
    if isinstance(out, FallbackReason):
        raise RuntimeError(f"aklr {_WHAT}: the front op declines ({out.value}) a width every rank set up")
    return b


def post_moe(glue, moe_out, b, nxt_norm):
    """``DecodeGlue._post_moe`` as the post-MoE norm op, at a width ``_setup`` claimed for it and with the next
    layer's input norm: (an ``Mxfp8Carry`` of that layer's MXFP8 attention input and residual, that residual); None,
    before launching anything, otherwise (vLLM's ``_post_moe`` runs). It reads ``b``'s residual and width alone,
    which vLLM's launch writes too: ``b`` may come from either (vLLM's own ``_post_moe`` takes its fused op after
    either of its launches). Never a FallbackReason: a decline at a claimed width raises."""
    if nxt_norm is None or b.s not in getattr(glue, "_aklr_post", ()):
        return None
    from vllm.models.minimax_m3.amd.glue.carry import Mxfp8Carry

    moe_out, residual, weight = ranks.aligned(moe_out.contiguous(), b.res_out, nxt_norm.weight)
    out = minimax_m3_post_moe_norm(moe_out, residual, weight, eps=nxt_norm.variance_epsilon)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"aklr {_WHAT}: the post-MoE norm declines ({out.value}) a width every rank set up"
        )
    x_q, x_scale, residual_out = out
    return Mxfp8Carry(x_q, x_scale, residual_out), residual_out
