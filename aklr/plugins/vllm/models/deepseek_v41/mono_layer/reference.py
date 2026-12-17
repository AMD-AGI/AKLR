# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: nothing rounded in between but what the contract rounds. Each rank's
call runs on its own device; the group's sums run in rank order on the calling rank's, as the kernel's peer reductions
leave them on every rank.

The rounding points are vLLM's mono decode's: the seam's folded streams and layer input, the norms' outputs, wqkv_a's
q_a and latent, wq_b's q before and after its RoPE, the attention's merged output before and after its inverse RoPE,
wo_a's and wo_b's outputs and the group's sums to bf16; every MXFP8 activation (a 32-group's E8M0 scale) and V4 record
(a 64-block's) as the kernels quantize it. Where a quantized value's code may land a step either way off a sum in
another order, the check compares the decoded values within that step."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference

__all__ = [
    "HC",
    "HIDDEN",
    "MAX_ROWS",
    "MOE_INTER",
    "Q_RANK",
    "RECORD",
    "SHARD_ROWS",
    "TOPK",
    "MonoLayerReference",
]

HIDDEN = 5120
HC = 4  # the residual's streams
Q_RANK = 1280
TOPK = 512  # a compressed layer's top-k compressed rows
RECORD = 584  # a V4 record's bytes: 576 of data, then 8 of scales
MOE_INTER = 2304  # a routed and the shared expert's intermediate width, split over the TP group
MAX_ROWS = 16  # the rows one launch takes: a token tile
SHARD_ROWS = 16  # the rows a sharded seam takes at most (one token tile)

KEYS = TOPK + 256  # a row's keys at most: its top-k rows and its widest window
DATA = RECORD - 8  # a record's data: 448 E4M3 nope values, then 64 bf16 rope values
NOPE = 448  # a head's and a record's dims RoPE leaves
ROPE = 64  # the dims it turns, GPT-J style: 32 pairs
_EPS = 1e-20  # every RMSNorm's
_HC_EPS = 1e-6
_SINKHORN = 20
_LIMIT = 10.0  # swiglu_limit
_ROUTED_SCALE = 1.5
# a route two kernels may pick either way, relative to the row's top biased score: the attention's p in bf16 moves
# the MoE's input by about 2^-8 of it, a score by a few thousandths
_ROUTE_WIDTH = 2.0**-7
_FLT_MIN = torch.finfo(torch.float32).tiny


def _bf(x):
    return rounded_to_bfloat16(x)


def _ceil_exp(x):
    """The biased exponent of the least power of two >= x (float32, >= 0), as the kernels take an E8M0 code; a
    subnormal's is 1."""
    bits = x.contiguous().view(torch.int32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()


def _pow2(code):
    """2^(code - 127): an E8M0 code's scale."""
    return torch.exp2(code.float() - 127)


def _mxfp8(x, floor=_FLT_MIN, lowest=0, by_reciprocal=False):
    """x [..., K] through MXFP8, dequantized, as the kernels quantize an activation: a 32-group's E8M0 code the least
    power of two >= max(amax, floor) / 448 (aiter's multiplies by 1 / 448 instead), clamped to [lowest, 254]; its
    values E4M3 (RNE, saturating)."""
    groups = x.unflatten(-1, (-1, 32))
    amax = groups.abs().amax(-1, keepdim=True).clamp(min=floor)
    code = _ceil_exp(amax * (1.0 / 448) if by_reciprocal else amax / 448).clamp(lowest, 254)
    values = (groups * _pow2(254 - code)).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (values * _pow2(code)).flatten(-2)


def _mx_weight(weight, codes):
    """An MXFP8 weight in float32: E4M3 times its 32 x 32 block's E8M0 scale."""
    scale = _pow2(codes).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return weight.float() * scale[: weight.shape[0], : weight.shape[1]]


def _rms_norm(x, weight, eps=_EPS):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()


def _rope(x, cos, sin):
    """GPT-J style: each pair 2i, 2i + 1 turned by cos[i], sin[i] (-sin: back)."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def _cos_sin(table, positions):
    """The rotary table's cosines and sines [rows, 32] at positions (32 cosines, then the sines)."""
    rows = table.float()[positions.long()]
    return rows[:, : ROPE // 2], rows[:, ROPE // 2 :]


# ---------------------------------------------------------------- V4 records
def _flat(cache):
    """A pool's pages as their bytes: a page holds its records' data, then their scales."""
    return cache.reshape(cache.shape[0], -1)


def _record_values(cache, slots):
    """[len(slots), 512] float32: the V4 records at slots (each >= 0) decoded, E4M3 times its 64-block's E8M0 scale,
    then the bf16 rope values."""
    page, flat = cache.shape[1], _flat(cache)
    slots = slots.long()
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    data = flat[at, off * DATA + torch.arange(DATA, device=flat.device)]
    codes = flat[at, page * DATA + off * 8 + torch.arange(7, device=flat.device)]
    nope = data[:, :NOPE].view(torch.float8_e4m3fn).float() * _pow2(codes).repeat_interleave(64, -1)
    return torch.cat((nope, data[:, NOPE:].contiguous().view(torch.bfloat16).float()), dim=-1)


def _write_records(cache, slots, values):
    """Each row's V4 record of values [rows, 512] into cache at its slot (-1: none): the nope dims E4M3 at a
    64-block's E8M0 scale ceil(log2(max(amax, 1e-4) / 448)), the rope dims bf16."""
    keep = slots >= 0
    slots, values = slots[keep].long(), values[keep]
    if not len(slots):
        return
    blocks = values[:, :NOPE].unflatten(-1, (NOPE // 64, 64))
    code = _ceil_exp(blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448)
    nope = (blocks * _pow2(254 - code)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = values[:, NOPE:].to(torch.bfloat16).view(torch.uint8)
    page, flat = cache.shape[1], _flat(cache)
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    flat[at, off * DATA + torch.arange(DATA, device=flat.device)] = torch.cat((nope.flatten(1), rope), dim=-1)
    scales = torch.cat(
        (code.squeeze(-1).to(torch.uint8), code.new_zeros(len(slots), 1, dtype=torch.uint8)), -1
    )
    flat[at, page * DATA + off * 8 + torch.arange(8, device=flat.device)] = scales


def _pool_failure(actual, expected, slots):
    """Why actual, the SWA pool after the rows' writes, is not expected, or None: each record at slots (-1: none)
    decoded within an E4M3 step (its rope values a bf16 step) of the reference's, plus 2^-6 of its block's largest: a
    bf16 step of the normed input moves an MXFP8 code of the projection's input, and every output by up to about that
    much. Every other byte exact."""
    page, pages = expected.shape[1], expected.shape[0]
    slots = slots[slots >= 0].long()
    untouched = torch.ones(pages, page * RECORD, dtype=torch.bool, device=expected.device)
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    untouched[at, off * DATA + torch.arange(DATA, device=slots.device)] = False
    untouched[at, page * DATA + off * 8 + torch.arange(8, device=slots.device)] = False
    if not _flat(actual)[untouched].equal(_flat(expected)[untouched]):
        return "a byte no row writes changed"
    if not len(slots):
        return None
    got, want = _record_values(actual, slots), _record_values(expected, slots)
    error = (got - want).abs()
    block_top = want[:, :NOPE].unflatten(-1, (-1, 64)).abs().amax(-1).repeat_interleave(64, -1)
    nope_ok = error[:, :NOPE] <= 2.0**-3 * want[:, :NOPE].abs() + 2.0**-6 * block_top
    rope_top = want[:, NOPE:].abs().amax(-1, keepdim=True)
    rope_ok = error[:, NOPE:] <= 2.0**-7 * want[:, NOPE:].abs() + 2.0**-6 * rope_top
    ok = torch.cat((nope_ok, rope_ok), dim=-1)
    if ok.all():
        return None
    r, c = (~ok).nonzero()[0].tolist()
    return (
        f"{int((~ok).sum())} record values past a step of the reference's; the first: slot {int(slots[r])} value {c} "
        f"{float(got[r, c])} for {float(want[r, c])}"
    )


# ---------------------------------------------------------------- the seams and the front
def _seam(call, prefix, parts, x, fold):
    """(streams, post, comb, pre, normed, layer input) of a seam on call's rows, its weights call's ``prefix`` ones
    (``ffn_``: the FFN seam's): with fold, stream k of the residual takes ((post_k x + comb_0k r_0) + comb_1k r_1) +
    comb_2k r_2 + comb_3k r_3, to bf16; the mixes, hc_fn times the streams over their RMS, make this sublayer's pre,
    post and comb; the layer input is the streams weighted by pre_in, to bf16, through RMSNorm to bf16.
    ``parts``: [(streams, post_in, comb_in, pre_in, columns)], each column slice of the streams and the layer input
    its part's (a sharded seam's: each rank's slice its own; else one part of every column)."""
    settled, layer_parts = [], []
    for streams, post_in, comb_in, pre_in, columns in parts:
        streams = streams[..., columns].float()
        if fold:
            post, comb = post_in.float().reshape(-1, HC), comb_in.float()
            mixed = post[..., None] * x[..., columns].float()[:, None] + comb[:, 0, :, None] * streams[:, :1]
            for j in range(1, HC):
                mixed = mixed + comb[:, j, :, None] * streams[:, j : j + 1]
            streams = _bf(mixed)
        pre_in = pre_in.float()
        layer_input = pre_in[:, 0, None] * streams[:, 0]
        for h in range(1, HC):
            layer_input = layer_input + pre_in[:, h, None] * streams[:, h]
        settled.append(streams)
        layer_parts.append(layer_input)
    streams, layer_input = torch.cat(settled, -1), torch.cat(layer_parts, -1)
    flat = streams.flatten(1)
    mix = flat @ call[f"{prefix}hc_fn"].float().T
    mix = mix * (flat.square().sum(-1, keepdim=True) / flat.shape[1] + _EPS).rsqrt()
    scale, base = call[f"{prefix}hc_scale"].float(), call[f"{prefix}hc_base"].float()
    pre = torch.sigmoid(mix[:, :HC] * scale[0] + base[:HC]) + _HC_EPS
    post = 2 * torch.sigmoid(mix[:, HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    comb = (mix[:, 2 * HC :] * scale[2] + base[2 * HC :]).unflatten(-1, (HC, HC))
    comb = comb.softmax(-1) + _HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + _HC_EPS)
    for _ in range(_SINKHORN - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + _HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + _HC_EPS)
    normed = _bf(_rms_norm(_bf(layer_input), call[f"{prefix}norm_weight"]))
    return streams, post, comb, pre, normed, layer_input


def _columns(tp):
    """Each rank's column slice of a sharded seam: hidden / tp columns from rank * hidden / tp."""
    span = HIDDEN // tp
    return [slice(r * span, (r + 1) * span) for r in range(tp)]


def _x(calls, call):
    """The x a call folds in: the group's x summed in rank order in f32, to bf16, where it takes x as partials
    (x_partial, a post owed); else its own."""
    if not (call.get("x_partial") and call["fold"]):
        return call["x"]
    device = call["x"].device
    total = calls[0]["x"].float().to(device)
    for c in calls[1:]:
        total = total + c["x"].float().to(device)
    return _bf(total)


def _shard_in(calls, call):
    """Whether a call's attention seam is sharded: shard_in with x_partial, a post owed, on a call of at most
    SHARD_ROWS rows of a group of more than one rank."""
    rows = call["positions"].shape[0]
    return bool(
        call.get("shard_in")
        and call.get("x_partial")
        and call["fold"]
        and len(calls) > 1
        and rows <= SHARD_ROWS
    )


def _shard_out(calls, call):
    """Whether a call's FFN seam is sharded: shard_out with out_partial on a call of at most SHARD_ROWS rows of a
    group of more than one rank."""
    rows = call["positions"].shape[0]
    return bool(call.get("shard_out") and call.get("out_partial") and len(calls) > 1 and rows <= SHARD_ROWS)


def _wq_b(call, qr):
    """q from q_norm's output qr: wq_b on its MXFP8, the rope dims turned (the call's heads)."""
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    q = _bf(_mxfp8(qr) @ _mx_weight(call["wqb"], call["wqb_scale"]).T).unflatten(-1, (-1, 512))
    return _bf(torch.cat((q[..., :NOPE], _rope(q[..., NOPE:], cos[:, None], sin[:, None])), dim=-1))


def _front(calls, rank, normed_x8=False):
    """The rank's attention seam and front: (seam, q, the SWA pool with the rows' records written, q_norm's output
    qr). wqkv_a's input is
    the MXFP8 of bf16(bf16(layer input) x norm weight), without the rstd, which q_norm and kv_norm cancel; with
    ``normed_x8`` (vLLM's K1 past one token tile) the MXFP8 of the normed input. A sharded
    seam (shard_in) takes each rank's column slice of the streams from that rank's call. A call without wq_b
    (deepseek_v41_tokpar_front's) has no q."""
    call = calls[rank]
    device = call["residual"].device
    owners = (
        zip(calls, _columns(len(calls)), strict=True) if _shard_in(calls, call) else [(call, slice(None))]
    )
    parts = [
        tuple(c[n].to(device) for n in ("residual", "post", "comb", "pre")) + (columns,)
        for c, columns in owners
    ]
    seam = _seam(call, "", parts, _x(calls, call), call["fold"])
    x8 = _mxfp8(seam[4] if normed_x8 else _bf(_bf(seam[5]) * call["norm_weight"].float()))
    qkv = x8 @ _mx_weight(call["wqkv"], call["wqkv_scale"]).T
    qr = _bf(_rms_norm(_bf(qkv[:, :Q_RANK]), call["q_norm_weight"]))
    latent = _rms_norm(_bf(qkv[:, Q_RANK:]), call["kv_norm_weight"])
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    kv = torch.cat((latent[:, :NOPE], _rope(latent[:, NOPE:], cos, sin)), dim=-1)
    cache = call["swa_cache"].clone(memory_format=torch.contiguous_format)  # pages a block apart
    _write_records(cache, call["slots"], kv)
    return seam, _wq_b(call, qr) if "wqb" in call else None, cache, qr


def _topk(call):
    """(topk_slots, topk_lens): each row's first min((position + 1) // ratio, 512) local top-k indices as slots of
    comp_cache through its request's compressed blocks, -1 for a local index under 0; none without a ratio."""
    rows, ratio = call["positions"].shape[0], call["ratio"]
    device = call["positions"].device
    if not ratio:
        return torch.full((rows, TOPK), -1, dtype=torch.long, device=device), torch.zeros(
            rows, dtype=torch.long
        )
    lens = ((call["positions"].long() + 1) // ratio).clamp(max=TOPK)
    local = call["topk_indices"].long()
    page = call["comp_cache"].shape[1]
    table = call["comp_block_table"].long()[call["token_to_req"].long()]
    blocks = table.gather(1, local.clamp(min=0) // page)
    slots = torch.where(local >= 0, blocks * page + local.clamp(min=0) % page, -1)
    return slots, lens.cpu()


def _key_table(call):
    """(keys, kinds) of each row: its top-k rows' slots then its window's (a top-k row's kind 1), the -1s left out; a
    pad row (slot -1) reads none."""
    topk_slots, topk_lens = _topk(call)
    rows = []
    for t in range(call["positions"].shape[0]):
        if int(call["slots"][t]) < 0:
            rows.append((torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool)))
            continue
        top = topk_slots[t, : int(topk_lens[t])].cpu()
        window = call["window_slots"][t, : int(call["window_lens"][t])].long().cpu()
        top, window = top[top >= 0], window[window >= 0]
        kinds = torch.cat(
            (torch.ones(len(top), dtype=torch.bool), torch.zeros(len(window), dtype=torch.bool))
        )
        rows.append((torch.cat((top, window)), kinds))
    return rows


# ---------------------------------------------------------------- the attention, the MoE
def _attention(call, q, cache, keys):
    """This rank's attention output on every row before the group's sum: each head over the keys its row reads (a
    top-k row in comp_cache, a window slot in the SWA pool), softmax(q . k / sqrt(512)) with the head's sink in the
    denominator, to bf16, the rope dims turned back, to bf16, in MXFP8; each group's eight heads through wo_a to bf16,
    in MXFP8 through wo_b to bf16."""
    q = q.float()
    rows, heads = q.shape[:2]
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    sink = call["sink"].float()
    heads_out = q.new_zeros(rows, heads, 512)
    for t, (slots, is_top) in enumerate(keys):
        slots, is_top = slots.to(q.device), is_top.to(q.device)
        values = q.new_empty(len(slots), 512)
        if is_top.any():
            values[is_top] = _record_values(call["comp_cache"], slots[is_top])
        if (~is_top).any():
            values[~is_top] = _record_values(cache, slots[~is_top])
        scores = q[t] @ values.T * 512**-0.5
        top = torch.maximum(scores.amax(-1), sink) if len(slots) else sink
        p = (scores - top[:, None]).exp()
        total = p.sum(-1) + (sink - top).exp()
        o = _bf(p @ values / total[:, None])
        heads_out[t] = torch.cat((o[:, :NOPE], _bf(_rope(o[:, NOPE:], cos[t], -sin[t]))), dim=-1)
    woa = _mx_weight(call["woa"], call["woa_scale"])
    groups = _mxfp8(heads_out).flatten(1).unflatten(-1, (-1, 8 * 512))
    y = torch.cat([groups[:, g] @ woa[g * 1024 : (g + 1) * 1024].T for g in range(groups.shape[1])], dim=-1)
    return _bf(_mxfp8(_bf(y)) @ _mx_weight(call["wob"], call["wob_scale"]).T)


def _routed(call, x, e):
    """Routed expert e's output on rows x (MXFP8 at aiter's rule): down(MXFP8(bf16(min(gate, 10) sigmoid(min(gate,
    10)) clamp(up, -10, 10)))), each MXFP4 weight at its E8M0 scales, over the expert's real intermediate on this rank
    (the padding past it unread)."""
    real = MOE_INTER // call["tp_size"]
    gate, up = (x @ mxfp4_weight(call["w13"][e], call["w13_scale"][e]).T).chunk(2, dim=-1)
    gate, up = gate[:, :real].clamp(max=_LIMIT), up[:, :real].clamp(-_LIMIT, _LIMIT)
    mid = _mxfp8(_bf(gate * torch.sigmoid(gate) * up), floor=1e-10, lowest=1, by_reciprocal=True)
    return mid @ mxfp4_weight(call["w2"][e], call["w2_scale"][e])[:, :real].T


def _moe(call, x):
    """(This rank's MoE output on x before the group's sum, its rows of unsure routes): router logits in f32,
    sqrt(softplus) scores, the topk experts by score plus correction_bias (aiter's order), their weights the
    renormalized scores times 1.5; each pick's output times its weight to bf16, added in pick order to bf16; plus the
    shared expert (MXFP8, gate and up to bf16, min(gate, 10) to bf16, silu to bf16, times clamp(up, -10, 10) to bf16,
    down to bf16), to bf16."""
    rows, topk = x.shape[0], call["topk"]
    logits = x @ call["router_weight"].float().T
    routing = DeepseekV4RouterReference().reference(
        router_logits=logits,
        correction_bias=call["correction_bias"],
        topk_ids=torch.empty(rows, topk, dtype=torch.int32, device=x.device),
        n_shared=0,
        renormalize=True,
        routed_scaling_factor=_ROUTED_SCALE,
    )
    weights, ids = routing["topk_weights"], routing["topk_ids"].long()
    x_routed = _mxfp8(x, floor=1e-10, lowest=1, by_reciprocal=True)
    out = x.new_zeros(rows, HIDDEN)
    for j in range(topk):
        for e in ids[:, j].unique().tolist():
            picked = ids[:, j] == e
            down = _routed(call, x_routed[picked], e)
            out[picked] = _bf(out[picked] + _bf(down * weights[picked, j, None]))
    gate_up = _mxfp8(x) @ _mx_weight(call["shared_gate_up"], call["shared_gate_up_scale"]).T
    gate, up = _bf(gate_up).chunk(2, dim=-1)
    gate = _bf(gate.clamp(max=_LIMIT))
    mid = _bf(_bf(gate * torch.sigmoid(gate)) * up.clamp(-_LIMIT, _LIMIT))
    shared = _bf(_mxfp8(mid) @ _mx_weight(call["shared_down"], call["shared_down_scale"]).T)
    scores = torch.where(logits > 20, logits, torch.nn.functional.softplus(logits)).sqrt()
    biased = (scores + call["correction_bias"].float()).topk(topk + 1, dim=-1).values
    unsure = biased[:, -2] - biased[:, -1] <= _ROUTE_WIDTH * biased[:, 0].abs()
    return _bf(out + shared), unsure


def _aux(calls, call, streams, rank):
    """The capture: each row's mean over the attention seam's streams, the f32 sum of their bf16 values in stream
    order times 1/4, to bf16; a sharded seam (shard_in) writes the rank's columns alone."""
    total = streams[:, 0]
    for h in range(1, HC):
        total = total + streams[:, h]
    mean = _bf(total * (1.0 / HC)).bfloat16()
    if not _shard_in(calls, call):
        return mean
    columns = _columns(len(calls))[rank]
    aux = call["aux"].clone()
    aux[:, columns] = mean[:, columns]
    return aux


class MonoLayerReference(DistOpReference):
    """The layer on every rank: each rank's front on its own weights, the group's attention outputs summed in rank
    order, each rank's FFN seam and MoE, the group's MoE outputs summed in rank order.

    The check: the SWA pool by its decoded records, the rest by the contract's bounds on the rows whose routes are
    sure; a row of a near-tie route may take either route (its input a bf16 step off), so its out is only required
    finite."""

    normed_x8 = False  # wqkv_a's input: the MXFP8 of the normed input (``_front``)

    def reference(self, calls, rank):
        call, tp = calls[rank], len(calls)
        device = call["residual"].device
        fronts = [_front(calls, r, self.normed_x8) for r in range(tp)]
        attention = _bf(
            sum(
                _attention(c, q, cache, _key_table(c)).to(device)
                for c, (_, q, cache, _) in zip(calls, fronts, strict=True)
            )
        )
        seams = [tuple(t.to(device) for t in front[0][:4]) for front in fronts]
        moes = []
        for r, c in enumerate(calls):
            # a sharded FFN seam (shard_out) takes each rank's column slice of the streams from that rank's seam
            owners = (
                zip(seams, _columns(tp), strict=True) if _shard_out(calls, c) else [(seams[r], slice(None))]
            )
            ffn = _seam(c, "ffn_", [(*seam, columns) for seam, columns in owners], attention, True)
            moes.append((ffn, _moe(c, ffn[4])))
        if call.get("out_partial"):
            out = moes[rank][1][0]  # this rank's partial, which the next layer's call sums
        else:
            out = _bf(sum(o.to(device) for _, (o, _) in moes))
        streams, post, comb, pre = moes[rank][0][:4]
        expected = {
            "out": out.bfloat16(),
            "residual_out": streams.bfloat16(),
            "post_out": post.unsqueeze(-1),
            "comb_out": comb,
            "pre_out": pre,
            "swa_cache": fronts[rank][2],
            "written_slots": calls[rank]["slots"],
            "unsure_rows": torch.stack([u.to(device) for _, (_, u) in moes]).any(0),
        }
        if _shard_out(calls, call):
            columns = _columns(tp)[rank]
            expected["shard_columns"] = torch.tensor([columns.start, columns.stop])
        if "aux" in call:  # an index layer's call has none
            expected["aux"] = _aux(calls, call, fronts[rank][0][0], rank) if call["capture"] else call["aux"]
        return expected

    def check(self, outputs, expected, schema):
        unsure = expected["unsure_rows"]
        if not torch.isfinite(outputs["out"][unsure].float()).all():
            return {"out": "a row of a near-tie route is not finite"}
        out = torch.where(unsure[:, None], expected["out"], outputs["out"])
        residual = outputs["residual_out"]
        if expected.get("shard_columns") is not None:
            # with shard_out the call writes its own columns alone
            lo, hi = expected["shard_columns"].tolist()
            residual = expected["residual_out"].clone()
            residual[..., lo:hi] = outputs["residual_out"][..., lo:hi]
        failures = super().check(
            {**outputs, "out": out, "residual_out": residual, "swa_cache": expected["swa_cache"]},
            expected,
            schema,
        )
        pool = _pool_failure(outputs["swa_cache"], expected["swa_cache"], expected["written_slots"])
        if pool is not None:
            failures["swa_cache"] = pool
        return failures
