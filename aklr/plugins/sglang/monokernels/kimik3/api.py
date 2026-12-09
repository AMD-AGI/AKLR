# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The launches' entry functions, which ``spec.py`` calls, and the routes of ``kimik3_dcp_combine``.

``kimik3_dcp_combine`` is a Kimi-K3 MLA layer's DCP reduce with its output gate. sglang 1.0.0's
forward_absorb_rocm_core projects the attention partials of every head before the merge on the a2a backend and
calls ``dcp_a2a_lse_reduce`` on them (``_dcp_project_partials``' output): a pack, one NCCL all-to-all and the LSE
combine, then the o_proj wrapper's gate, four launches a layer in every decode and verify step. Two routes take
that: the one around the layer's ``_dcp_project_partials`` notes the layer and the partials it returns; the one
around ``dcp_a2a_lse_reduce`` takes the noted layer, when its call is on those partials, and runs the reduce and
the layer's pending output gate as the op's one launch, leaving the wrapper no gate. Every other call is sglang's
own reduce. The op's kernel waits inside itself on every other rank of the group, so every rank must take the
same verdict: each one's comes from the call's shapes, the group and the dispatch table, alike on every rank.

A route that runs sglang's DCP verify in place of its aiter backend can leave the backend's masking of the rows a
rank's KV shard has no key for to the reduce (``defer_empty_rows``): the launch then puts those rows' partials as 0
and their lse as -1e30, and where the reduce stays sglang's they are masked before it.

The first reduce a process takes outside a graph capture is checked against sglang's own on seeded partials, LSE
and gate (a collective: every rank makes it). If any rank's is out of the bound, the launch is off on every rank:
that call and every later one are sglang's reduce, and the server keeps serving. In a graph capture, the layers
each capture takes are logged against the eager pass at the same rows before it."""

from __future__ import annotations

import functools
import logging

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.monokernels.kimik3.contract import (
    KIMIK3_DCP_COMBINE,
    KIMIK3_KDA_FRONT,
    KIMIK3_POST_ATTN,
)

__all__ = ["kimik3_dcp_combine", "kimik3_kda_front", "kimik3_post_attn"]

_LOGGER = logging.getLogger(__name__)
_FORWARD_MLA_ROCM = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"
# the worst head's relative L2 distance to sglang's reduce and gate at the first reduce: both round the reduce to
# bf16 once from float32 sums, then gate it as sglang's kimi_k3_mla_output_gate
_CHECK_REL = 0.01
_CHECK_SEED = 3101  # plus the rank


@api(KIMIK3_POST_ATTN)
def kimik3_post_attn(
    core,
    prefix,
    bank,
    o_weight,
    res_proj_weight,
    res_norm_weight,
    post_norm_weight,
    router_weight,
    correction_bias,
    latent_down_weight,
    shared_gate_up_weight,
    shared_down_weight,
    w1,
    w1_scale,
    w2,
    w2_scale,
    latent_norm_weight,
    latent_up_weight,
    topk=16,
    tp_size=1,
    n_blocks=8,
    new_block=False,
    eps=1e-5,
    out=None,
): ...


@api(KIMIK3_KDA_FRONT)
def kimik3_kda_front(
    prefix,
    bank,  # a starting block's row written in place
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    qkvg_weight,
    bfa_weight,
    fb_weight,
    conv_weight,
    conv_state,  # written in place
    cache_indices,
    conv_window,  # written in place
    window_indices,
    a_log,
    dt_bias,
    ssm_state,
    ring_v,  # the rings written in place
    ring_k,
    ring_g,
    ring_beta,
    onorm_weight,
    n_blocks=8,
    write_bank=False,
    eps=1e-5,
    scale=128**-0.5,
    lower_bound=-5.0,
    core=None,
): ...


@api(KIMIK3_DCP_COMBINE)
def kimik3_dcp_combine(
    partials, lse, gate=None, empty=None, tp_size=8, base_e=True, gated=True, masked=False, out=None
): ...


# the routes' state on this rank: [the K3 MLA layer whose _dcp_project_partials ran last, the partials it
# returned]; the keys said once; whether the first reduce was checked; whether that check turned the launch off;
# rows -> the layer ids of the latest eager pass at those rows; the layer ids of the graph capture under way;
# [the layer id, its empty rows] a verify route deferred to the layer's reduce (defer_empty_rows)
_NOTED: list = [None, None]
_SAID: set = set()
_CHECKED: list = [False]
_OFF: list = [False]
_EAGER: dict = {}
_CAPTURE: list = []
_EMPTY: list = [None, None]
_VERSIONS = ("1.0.0",)
# an empty row's lse, as sglang's aiter backend masks it
_EMPTY_LSE = -1e30


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


def _say(message: str, once: str | None = None) -> None:
    """``message`` on rank 0 (every rank takes the same verdicts), once a process for a key ``once``."""
    if once is not None:
        if once in _SAID:
            return
        _SAID.add(once)
    if _rank() == 0:
        _LOGGER.warning("[k3 dcp] %s", message)


@functools.cache
def _routes_installed() -> bool:
    return sglang_version_matches(sglang_version(), _VERSIONS)


def defer_empty_rows(layer_id: int, empty) -> bool:
    """For a route that runs sglang 1.0.0's DCP verify (aiter's) in place of the backend, which masks the rows
    this rank's KV shard has no key for before the merge: whether layer ``layer_id``'s next reduce applies
    ``empty`` ([rows] bool) itself, the partials there taken as 0 and the lse as -1e30 whatever the attention left
    in them, inside kimik3_dcp_combine's launch or before sglang's reduce; then the caller does not mask them. False:
    the caller masks them. Raises where the rows deferred before were never applied: the reduce did not reach this
    module's route."""
    import torch

    if _EMPTY[0] is not None:
        raise RuntimeError(
            f"[k3 dcp] layer {_EMPTY[0]}'s empty rows were deferred to its reduce, which never applied them"
        )
    if _OFF[0] or torch.compiler.is_compiling() or not _routes_installed():
        return False
    _EMPTY[:] = [layer_id, empty]
    return True


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention._dcp_project_partials", versions=_VERSIONS, around=True
)
def _dcp_project_partials(project, self, attn_output):
    """sglang's projection of the layer's partials, the layer and its result noted for the reduce: sglang hands
    the result to dcp_a2a_lse_reduce next. Noted afresh at every call: a reduce takes the layer only on these
    partials."""
    partials = project(self, attn_output)
    _NOTED[:] = [self, partials]
    return partials


@sglang_route(f"{_FORWARD_MLA_ROCM}.dcp_a2a_lse_reduce", versions=_VERSIONS, around=True)
def _dcp_a2a_lse_reduce(
    reduce,
    cp_attn_out,
    cp_attn_lse,
    cp_group,
    is_lse_base_on_e=True,
    cuda_graph_buffers=None,
    comm_backend="a2a",
):
    """The noted layer's reduce and output gate as kimik3_dcp_combine's launch, else sglang's reduce; the empty
    rows a verify route deferred to it (defer_empty_rows) applied either way."""
    attn, partials = _NOTED
    _NOTED[:] = [None, None]
    deferred, empty = _EMPTY
    _EMPTY[:] = [None, None]
    if deferred is not None and (
        empty.shape[0] != cp_attn_out.shape[0] or (attn is not None and attn.layer_id != deferred)
    ):
        raise RuntimeError(
            f"[k3 dcp] layer {deferred}'s {empty.shape[0]} empty rows reached the reduce of "
            f"{cp_attn_out.shape[0]} rows of layer {getattr(attn, 'layer_id', None)}"
        )

    def sglang(out, lse, empty=None):
        if empty is not None:
            import torch

            out = torch.where(empty[:, None, None], out.new_zeros(()), out)
            lse = lse.masked_fill(empty[:, None], _EMPTY_LSE)
        return reduce(
            out,
            lse,
            cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            cuda_graph_buffers=cuda_graph_buffers,
            comm_backend=comm_backend,
        )

    if _OFF[0] or attn is None or partials is not cp_attn_out:
        return sglang(cp_attn_out, cp_attn_lse, empty)
    reason = _declines(attn, cp_attn_out, cp_attn_lse, empty, cp_group, bool(is_lse_base_on_e), comm_backend)
    if reason is not None:
        _say(f"sglang's reduce kept: {reason}", once=reason)
        return sglang(cp_attn_out, cp_attn_lse, empty)
    import torch

    rows, heads = cp_attn_out.shape[:2]
    ranks = cp_group.world_size
    width = heads // ranks * cp_attn_out.shape[2]
    # the gate the o_proj wrapper would apply, computed as it computes it, and taken from it
    gate = attn._compute_output_gate(attn._gate_hidden_states)
    attn._gate_hidden_states = None
    if tuple(gate.shape) != (rows, width) or gate.dtype != torch.bfloat16 or not gate.is_contiguous():
        raise RuntimeError(
            f"[k3 dcp] layer {attn.layer_id}'s output gate is {tuple(gate.shape)} {gate.dtype}"
        )

    def combine(partials, lse, gate, empty):
        out = kimik3_dcp_combine(
            partials=partials,
            lse=lse,
            gate=gate,
            empty=empty,
            tp_size=ranks,
            base_e=bool(is_lse_base_on_e),
            gated=True,
            masked=empty is not None,
            out=partials.new_empty(rows, width),
        )
        if isinstance(out, FallbackReason):
            # the verdict was the same before the gate was taken, and alike on every rank
            raise RuntimeError(f"[k3 dcp] kimik3_dcp_combine declined after the gate was taken: {out.value}")
        return out.view(rows, heads // ranks, -1)

    out = combine(cp_attn_out, cp_attn_lse, gate, empty)
    if torch.cuda.is_current_stream_capturing():
        _captured(attn.layer_id, rows)
    else:
        _eager(attn.layer_id, rows)
        if not _CHECKED[0]:
            _CHECKED[0] = True
            if not _check(
                combine, sglang, cp_attn_out, cp_attn_lse, gate, empty, attn.layer_id, bool(is_lse_base_on_e)
            ):
                # off on every rank (the verdict is the group's): this call is sglang's reduce and the gate the
                # o_proj wrapper no longer has, and every later call sglang's
                _OFF[0] = True
                reduced = sglang(cp_attn_out, cp_attn_lse, empty)
                return _gated(reduced.flatten(1, 2), gate).view(reduced.shape)
    return out


def _declines(attn, partials, lse, empty, group, base_e: bool, comm_backend: str) -> str | None:
    """Why the noted layer's reduce stays sglang's, else None; alike on every rank."""
    import torch
    import torch.distributed as dist

    rows, heads = partials.shape[:2]
    ranks = group.world_size
    hidden = getattr(attn, "_gate_hidden_states", None)
    checks = (
        ("not the a2a backend", comm_backend != "a2a"),
        (
            "the DCP group is not torch.distributed's default group in rank order",
            not dist.is_initialized()
            or dist.get_world_size() != ranks
            or group.rank_in_group != dist.get_rank(),
        ),
        ("partials not [rows, heads, value width]", partials.dim() != 3 or heads % ranks),
        ("no output gate pending", not getattr(attn, "use_output_gate", False) or hidden is None),
        ("the gate's input is not the partials' rows", hidden is not None and hidden.shape[0] != rows),
        (
            "g_proj is not a bf16 projection to this rank's heads",
            not hasattr(attn, "g_proj")
            or attn.g_proj.weight.dtype != torch.bfloat16
            or attn.g_proj.weight.shape[0] * ranks != heads * partials.shape[-1],
        ),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        return ", ".join(failed)
    width = heads // ranks * partials.shape[2]
    reason = kimik3_dcp_combine.fallback_reason(
        partials=partials,
        lse=lse,
        gate=partials.new_empty(rows, width),
        empty=empty,
        tp_size=ranks,
        base_e=base_e,
        gated=True,
        masked=empty is not None,
        out=partials.new_empty(rows, width),
    )
    return None if reason is None else f"kimik3_dcp_combine: {reason.value} at {rows} rows"


def _eager(layer: int, rows: int) -> None:
    """Note an eager pass's reduce at ``rows``: a pass restarts at a layer it already took."""
    layers = _EAGER.setdefault(rows, [])
    if layer in layers:
        layers.clear()
    layers.append(layer)


def _captured(layer: int, rows: int) -> None:
    """Note a reduce a graph capture takes; once the capture has taken as many as the eager pass at its rows did
    (sglang runs one before capturing), say whether it took the same layers, each once."""
    capture = _CAPTURE
    if layer in capture:
        _say(f"a capture at {rows} rows took layer {layer} twice: {capture + [layer]}")
        capture.clear()
        return
    capture.append(layer)
    eager = _EAGER.get(rows, [])
    if len(capture) >= len(eager):
        same = "the eager pass's, each once" if capture == eager else f"not the eager pass's {eager}"
        _say(
            f"a capture at {rows} rows takes {len(capture)} layers' reduces ({capture[0]} .. {capture[-1]}): {same}"
        )
        capture.clear()


def _gated(x, gate):
    """The output gate on ``x`` [rows, width] as sglang 1.0.0's o_proj wrapper (_gated_o_proj_forward) applies
    it."""
    import torch
    from sglang.kernels.ops.elementwise import mla_output_gate

    if mla_output_gate.covered(x, gate):
        return mla_output_gate.kimi_k3_mla_output_gate(x, gate)
    return x * torch.sigmoid(gate)


def _check(combine, sglang, partials, lse, gate, empty, layer: int, base_e: bool) -> bool:
    """The launch against sglang's reduce and the wrapper's gate on seeded partials, LSE and gate of the call's
    shapes (and, where the call has empty rows, seeded empty rows whose partials are NaN), each rank's its own: the
    call's own can be the zeros of a capture window's eager pass. Whether every rank's worst head is within the
    bound: the group's verdict, so the ranks keep or drop the launch together. Collective."""
    import torch
    import torch.distributed as dist

    gen = torch.Generator(device=partials.device).manual_seed(_CHECK_SEED + _rank())
    seeded = torch.randn(partials.shape, generator=gen, device=partials.device).to(partials.dtype)
    seeded_lse = 4 * torch.randn(lse.shape, generator=gen, device=lse.device)
    seeded_gate = torch.randn(gate.shape, generator=gen, device=gate.device).to(gate.dtype)
    seeded_empty = None
    if empty is not None:
        seeded_empty = torch.rand(empty.shape, generator=gen, device=empty.device) < 0.25
        seeded = seeded.masked_fill(seeded_empty[:, None, None], float("nan"))
    mine = combine(seeded, seeded_lse, seeded_gate, seeded_empty).flatten(1).float()
    theirs = _gated(sglang(seeded, seeded_lse, seeded_empty).flatten(1).contiguous(), seeded_gate).float()
    heads = theirs.view(mine.shape[0], -1, partials.shape[2]).norm(dim=-1)
    rel = (mine - theirs).view(mine.shape[0], -1, partials.shape[2]).norm(dim=-1) / heads.clamp(min=1e-6)
    # NaN is no bound's: a NaN head counts as out of it on every rank. Each rank's worst head and its reference's
    # smallest head norm (seeded inputs: never the zeros of a dummy batch)
    mine_stats = torch.stack([rel.max().nan_to_num(nan=float("inf")), heads.min()])
    stats = mine_stats.new_empty(2 * dist.get_world_size())
    dist.all_gather_into_tensor(stats, mine_stats)
    worsts, norms = stats.view(-1, 2).T.tolist()
    shown = (
        f"each rank's worst head {', '.join(f'{w:.2e}' for w in worsts)}, "
        f"the smallest reference head norm {min(norms):.2e}"
    )
    if not max(worsts) < _CHECK_REL:
        _say(
            f"kimik3_dcp_combine off, sglang's reduce kept: the first reduce, {partials.shape[0]} rows of seeded "
            f"inputs at layer {layer}, is up to {max(worsts):.2e} from sglang's in a head (bound {_CHECK_REL}): "
            f"{shown}"
        )
        return False
    served = kimik3_dcp_combine.serving(
        partials=partials,
        lse=lse,
        gate=gate,
        empty=empty,
        tp_size=partials.shape[1] * partials.shape[2] // gate.shape[1],
        base_e=base_e,
        gated=True,
        masked=empty is not None,
        out=torch.empty_like(gate),
    )
    _say(
        f"from layer {layer} on, the DCP reduce and the output gate are kimik3_dcp_combine's one launch "
        f"({getattr(served, 'kernel_ref', served)}){', its empty rows in it' if empty is not None else ''}; the "
        f"first reduce, {partials.shape[0]} rows of seeded inputs, rel_l2 to sglang's: {shown}"
    )
    return True
