# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contracts say, in torch, in float32: nothing rounded in between but what a contract
rounds. Each rank's call runs on its own device; the group's sums run in rank order on the calling
rank's, as the kernels' peer reductions leave them on every rank.

The rounding points are the kernels', which are SGLang's: the seam's folded streams and layer input,
the norms' outputs, wqkv_a's q_a and latent, wq_b's q before and after its RoPE, the attention's
merged output before and after its inverse RoPE, wo_a's and wo_b's outputs and the group's sums to
bf16; every MXFP8 activation (a 32-group's E8M0 scale), V4 record (a 64-block's) and FP4 index
query or key (a 32-group's) as the kernels quantize it. Where a quantized value's code may land a
step either way off a sum in another order, the op's check compares the decoded values within that
step."""

import itertools

import torch

from aklr.core.contract.reference import DistOpReference, OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference

__all__ = [
    "DRAFT_STAGES",
    "ENGRAM_BLOCK",
    "ENGRAM_COLS",
    "ENGRAM_DIM",
    "ENGRAM_HEADS",
    "ENGRAM_K",
    "ENGRAM_LAYERS",
    "ENGRAM_N",
    "ENGRAM_NGRAM",
    "HC",
    "HIDDEN",
    "INDEX_DIM",
    "INDEX_HEADS",
    "KEYS",
    "MOE_INTER",
    "PLAN_CTAS",
    "Q_RANK",
    "RECORD",
    "TOPK",
    "AttnFfnReference",
    "AttnFrontReference",
    "CompressAttnFrontReference",
    "CompressIndexLayerReference",
    "DraftTailReference",
    "EngramKvReference",
    "IndexAttnFfnReference",
    "IndexLayerReference",
    "IndexLogitsReference",
    "IndexQueryAttnFrontReference",
    "IndexWalkPlanReference",
    "LayerReference",
    "MarkovBlockReference",
    "PostCombineReference",
    "PostGateReference",
    "TargetEndReference",
    "TargetTailReference",
    "VerifyHeadReference",
    "VerifyStartReference",
    "walk_plan",
]

HIDDEN = 5120
SHARD_ROWS = 16  # the rows a sharded seam takes at most (one token tile)
HC = 4  # the residual's streams
Q_RANK = 1280
TOPK = 512  # an index source's top-k compressed rows
WINDOW = 128
KEYS = TOPK + WINDOW  # a row's attention keys at most
RECORD = 584  # a V4 record's bytes: 576 of data, then 8 of scales
DRAFT_STAGES = 3  # DeepSeek-V4.1-Flash's DSpark draft's (dspark_target_layer_ids)
INDEX_HEADS = 32
INDEX_DIM = 128
PLAN_CTAS = 256  # the walk plan's workgroups
MOE_INTER = 2304  # a routed and the shared expert's intermediate width, split over the TP group

DATA = RECORD - 8  # a record's data: 448 E4M3 nope values, then 64 bf16 rope values
NOPE = 448  # a head's and a record's dims RoPE leaves
ROPE = 64  # the dims it turns, GPT-J style: 32 pairs
PLANE_PAGE = 64  # keys an FP4 index plane page
CHUNK = 128  # columns a walk plan task
WALK_ROWS = 6  # rows of one request a walk plan piece scores off each key load
_EPS = 1e-20  # every RMSNorm's but the compressor's and k_norm's
_HC_EPS = 1e-6
_SINKHORN = 20
_LIMIT = 10.0  # swiglu_limit
_ROUTED_SCALE = 1.5
# a route two kernels may pick either way, relative to the row's top biased score: the attention's p in bf16
# moves the MoE's input by about 2^-8 of it, a score by a few thousandths
_ROUTE_WIDTH = 2.0**-7
_FLT_MIN = torch.finfo(torch.float32).tiny
_FP4_AMAX_FLOOR = 6 * 2.0**-126
_INV6 = 0.1666666716337204  # float32(1 / 6), Triton's constant
_E2M1_EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _bf(x):
    return rounded_to_bfloat16(x)


def _ceil_exp(x):
    """The biased exponent of the least power of two >= x (float32, >= 0), as the kernels take an
    E8M0 code; a subnormal's is 1."""
    bits = x.contiguous().view(torch.int32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()


def _pow2(code):
    """2^(code - 127): an E8M0 code's scale."""
    return torch.exp2(code.float() - 127)


def _mxfp8(x, floor=_FLT_MIN, lowest=0, by_reciprocal=False):
    """x [..., K] through MXFP8, dequantized, as the kernels quantize an activation: a 32-group's
    E8M0 code the least power of two >= max(amax, floor) / 448 (vLLM's mxfp8_e4m3_quantize; aiter's
    multiplies by 1 / 448 instead), clamped to [lowest, 254]; its values E4M3 (RNE, saturating)."""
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


# ---------------------------------------------------------------- V4 records, FP4 values
def _record_values(cache, slots):
    """[len(slots), 512] float32: the V4 records at slots (each >= 0) decoded, E4M3 times its
    64-block's E8M0 scale, then the bf16 rope values. A page holds its records' data, then their
    scales."""
    pages, page = cache.shape[:2]
    flat = cache.reshape(pages, page * RECORD)
    slots = slots.long()
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    data = flat[at, off * DATA + torch.arange(DATA, device=flat.device)]
    codes = flat[at, page * DATA + off * 8 + torch.arange(7, device=flat.device)]
    nope = data[:, :NOPE].view(torch.float8_e4m3fn).float() * _pow2(codes).repeat_interleave(64, -1)
    return torch.cat((nope, data[:, NOPE:].contiguous().view(torch.bfloat16).float()), dim=-1)


def _write_records(cache, slots, values):
    """Each row's V4 record of values [rows, 512] into cache at its slot (-1: none): the nope dims
    E4M3 at a 64-block's E8M0 scale ceil(log2(max(amax, 1e-4) / 448)), the rope dims bf16."""
    keep = slots >= 0
    slots, values = slots[keep].long(), values[keep]
    if not len(slots):
        return
    blocks = values[:, :NOPE].unflatten(-1, (NOPE // 64, 64))
    code = _ceil_exp(blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448)
    nope = (blocks * _pow2(254 - code)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = values[:, NOPE:].to(torch.bfloat16).view(torch.uint8)
    pages, page = cache.shape[:2]
    flat = cache.view(pages, page * RECORD)
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    flat[at, off * DATA + torch.arange(DATA, device=flat.device)] = torch.cat((nope.flatten(1), rope), dim=-1)
    scales = torch.cat(
        (code.squeeze(-1).to(torch.uint8), code.new_zeros(len(slots), 1, dtype=torch.uint8)), -1
    )
    flat[at, page * DATA + off * 8 + torch.arange(8, device=flat.device)] = scales


def _pool_failure(actual, expected, slots, fake_quant=False, unchecked=None):
    """Why actual, a V4 pool after the rows' writes, is not expected, or None: each record at slots
    (-1: none) decoded within an E4M3 step (its rope values a bf16 step) of the reference's, plus
    2^-6 of its block's largest: a bf16 step of the normed input moves an MXFP8 code of the
    projection's input, and every output by up to about that much (the rotary table any finite
    values, a turned value its pair's error times up to |cos| + |sin|). Every other byte exact. With
    fake_quant (the compressor's records, on the E2M1 grid first) up to 1% of the values may be off
    by up to the grid's top step, a third of the record's largest. ``unchecked``: slots several rows
    write, whichever lands last, compared for nothing."""
    pages, page = expected.shape[:2]
    slots = slots[slots >= 0].long()
    untouched = torch.ones(pages, page * RECORD, dtype=torch.bool, device=expected.device)
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    untouched[at, off * DATA + torch.arange(DATA, device=slots.device)] = False
    untouched[at, page * DATA + off * 8 + torch.arange(8, device=slots.device)] = False
    if not actual.reshape(pages, -1)[untouched].equal(expected.reshape(pages, -1)[untouched]):
        return "a byte no row writes changed"
    if unchecked is not None:
        slots = slots[~torch.isin(slots, unchecked.long())]
    if not len(slots):
        return None
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    got, want = _record_values(actual, slots), _record_values(expected, slots)
    codes = expected.reshape(pages, -1)[at, page * DATA + off * 8 + torch.arange(7, device=slots.device)]
    error = (got - want).abs()
    block_top = want[:, :NOPE].unflatten(-1, (-1, 64)).abs().amax(-1).repeat_interleave(64, -1)
    nope_ok = error[:, :NOPE] <= 2.0**-3 * want[:, :NOPE].abs() + 2.0**-6 * block_top
    rope_top = want[:, NOPE:].abs().amax(-1, keepdim=True)
    rope_ok = error[:, NOPE:] <= 2.0**-7 * want[:, NOPE:].abs() + 2.0**-6 * rope_top
    ok = torch.cat((nope_ok, rope_ok), dim=-1)
    if fake_quant and int((~ok).sum()) <= 0.01 * want.numel():
        ok = error <= want.abs().amax(-1, keepdim=True) / 3 * (1 + 2.0**-3)
    if ok.all():
        return None
    r, c = (~ok).nonzero()[0].tolist()
    got_codes = actual.reshape(pages, -1)[
        at[r], page * DATA + off[r] * 8 + torch.arange(7, device=slots.device)
    ]
    return (
        f"{int((~ok).sum())} record values past a step of the reference's; the first: slot {int(slots[r])} value "
        f"{c} {float(got[r, c])} for {float(want[r, c])}, codes {got_codes.tolist()} for {codes[r].tolist()}"
    )


def _fp4_values(codes):
    """[..., 2 B] float32: the E2M1 pairs of codes [..., B] bytes, the low nibble first."""
    table = torch.tensor(_E2M1, device=codes.device)
    c = codes.view(torch.uint8).long()
    return torch.stack((table[c & 15], table[c >> 4]), dim=-1).flatten(-2)


def _e2m1_codes(x):
    """quantize_fp4_indexer_row's E2M1 code of x (at its scale): RNE, saturating at 6."""
    edges = torch.tensor(_E2M1_EDGES, device=x.device)
    magnitude = x.abs().clamp(max=6.0)[..., None]
    code = (magnitude >= edges).sum(-1)
    code = torch.where((magnitude == edges).any(-1) & (code % 2 == 1), code - 1, code)
    return code | torch.where((x < 0) & (code != 0), 8, 0)


def _fp4_grid(s):
    """s (within +-6) onto the E2M1 grid, RNE: steps of 0.5 below 2, 1 below 4, 2 past."""
    magnitude = s.abs()
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    return torch.where(s < 0, -1.0, 1.0) * torch.round(magnitude / step) * step


def _fp4_pack(v):
    """(bytes [..., 64], codes [..., 4]) of v [..., 128] in FP4 as quantize_fp4_indexer_row packs
    it: a 32-group's E8M0 code ceil(log2(max(amax / 6, 1e-4))) (1 .. 254), its E2M1 pairs."""
    groups = v.unflatten(-1, (-1, 32))
    code = _ceil_exp((groups.abs().amax(-1, keepdim=True) / 6).clamp(min=1e-4)).clamp(1, 254)
    e2m1 = _e2m1_codes(groups * _pow2(254 - code)).flatten(-2)
    return (e2m1[..., ::2] | (e2m1[..., 1::2] << 4)).to(torch.uint8), code.squeeze(-1)


def _fp4_failure(got_bytes, got_codes, want_bytes, want_codes):
    """Why FP4 groups (bytes [..., G, 16], codes [..., G]) are not the reference's, or None: each
    value within an E2M1 step of the reference's at the fake quant's scale, which is the larger
    scale's or twice it (the packed scale fits the fake-quantized amax, a power of two below at
    most), a code a step either way."""
    if ((got_codes.int() - want_codes.int()).abs() > 1).any():
        return "a scale code past a step of the reference's"
    scale = _pow2(torch.maximum(got_codes, want_codes).int() + 1)[..., None]
    got = _fp4_values(got_bytes) * _pow2(got_codes)[..., None]
    want = _fp4_values(want_bytes) * _pow2(want_codes)[..., None]
    magnitude = torch.maximum(got.abs(), want.abs()) / scale
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0)) * scale
    bad = (got - want).abs() > step
    if not bad.any():
        return None
    first = tuple(bad.nonzero()[0].tolist())
    group = first[:-1]
    return (
        f"{int(bad.sum())} FP4 values past a step of the reference's; the first at {first}: "
        f"{float(got[first])} for {float(want[first])}, codes {int(got_codes[group])} for {int(want_codes[group])}, "
        f"group {got[group].tolist()} for {want[group].tolist()}"
    )


# ---------------------------------------------------------------- the seam, K1's front
def _seam(call, x, fold, owners=None):
    """(streams, post, comb, pre, normed) of a seam on call's rows: with fold, stream k of the
    residual takes ((post_k x + comb_0k r_0) + comb_1k r_1) + comb_2k r_2 + comb_3k r_3, to bf16;
    the mixes, hc_fn times the streams over their RMS, make this sublayer's pre, post and comb; the
    layer input is the streams weighted by the call's pre (returned last, f32), to bf16, through
    RMSNorm to bf16.
    ``owners``: [(call, columns)] of a sharded seam (shard_in), each column slice's streams and layer
    input its owner call's residual, post, comb and pre."""
    parts, layer_parts = [], []
    for c, cols in owners or [(call, slice(None))]:
        streams = c["residual"][..., cols].float()
        if fold:
            post, comb = c["post"].float(), c["comb"].float()
            mixed = post[..., None] * x[..., cols].float()[:, None] + comb[:, 0, :, None] * streams[:, :1]
            for j in range(1, HC):
                mixed = mixed + comb[:, j, :, None] * streams[:, j : j + 1]
            streams = _bf(mixed)
        pre_in = c["pre"].float()
        layer_input = pre_in[:, 0, None] * streams[:, 0]
        for h in range(1, HC):
            layer_input = layer_input + pre_in[:, h, None] * streams[:, h]
        parts.append(streams)
        layer_parts.append(layer_input)
    streams, layer_input = torch.cat(parts, -1), torch.cat(layer_parts, -1)
    flat = streams.flatten(1)
    mix = flat @ call["hc_fn"].float().T
    mix = mix * (flat.square().sum(-1, keepdim=True) / flat.shape[1] + _EPS).rsqrt()
    scale, base = call["hc_scale"].float(), call["hc_base"].float()
    pre = torch.sigmoid(mix[:, :HC] * scale[0] + base[:HC]) + _HC_EPS
    post = 2 * torch.sigmoid(mix[:, HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    comb = (mix[:, 2 * HC :] * scale[2] + base[2 * HC :]).unflatten(-1, (HC, HC))
    comb = comb.softmax(-1) + _HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + _HC_EPS)
    for _ in range(_SINKHORN - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + _HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + _HC_EPS)
    normed = _bf(_rms_norm(_bf(layer_input), call["norm_weight"]))
    return streams, post, comb, pre, normed, layer_input


def _owners(call, tp):
    """[(rank, its rows)] of the rows each rank's seam takes in a step: token parallel, every rank
    its own share; else the calling rank all of them (rank None)."""
    m = call["positions"].shape[0]
    if not call.get("token_parallel", False):
        return [(None, slice(0, m))]
    n = m // tp
    return [(q, slice(q * n, (q + 1) * n)) for q in range(tp)]


def _sx8(call):
    """Whether a K1 of one launch with K2, or of a layer that does not index, hands wqkv_a its input from
    the seam's slices: a step of one token tile (at most SHARD_ROWS rows), not token parallel."""
    return call["positions"].shape[0] <= SHARD_ROWS and not call.get("token_parallel", False)


def _shard_owners(calls, call):
    """A call's ``_seam`` owners where its seam is sharded (shard_in with x_partial on a call of at most SHARD_ROWS
    rows, tp_size > 1, a post owed): each rank's hidden / tp_size columns its own; else None."""
    tp, rows = len(calls), call["positions"].shape[0]
    if not (
        call.get("shard_in") and call.get("x_partial") and call["fold"] and tp > 1 and rows <= SHARD_ROWS
    ):
        return None
    span = HIDDEN // tp
    return [(c, slice(r * span, (r + 1) * span)) for r, c in enumerate(calls)]


def _x(calls, call):
    """The x a call folds in: the group's x summed in rank order, to bf16, where it takes x as partials
    (x_partial, a post owed, not token parallel); else its own."""
    if not (call.get("x_partial") and call["fold"] and not call.get("token_parallel")):
        return call["x"]
    device = call["x"].device
    total = calls[0]["x"].float().to(device)
    for c in calls[1:]:
        total = total + c["x"].float().to(device)
    return _bf(total)


def _front(calls, rank, sx8=False):
    """K1's front on rank: (outputs, normed, qr, q_lat, streams), normed, qr and the MXFP8 q latent
    of every row, each row's from the rank whose seam takes it. ``sx8`` (``_sx8``): wqkv_a's input
    the MXFP8 of bf16(bf16(layer input) x norm weight), without the rstd, which q_norm and kv_norm
    cancel."""
    call = calls[rank]
    m, device = call["positions"].shape[0], call["residual"].device
    normed = torch.empty(m, HIDDEN, device=device)
    qr = torch.empty(m, Q_RANK, device=device)
    kv = torch.empty(m, 512, device=device)
    for q, rows in _owners(call, len(calls)):
        c = call if q is None else calls[q]
        seam = _seam(c, _x(calls, c), c["fold"], _shard_owners(calls, c))
        if q is None or q == rank:
            own = seam
        normed[rows] = seam[4]
        x8 = _mxfp8(_bf(_bf(seam[5]) * c["norm_weight"].float())) if sx8 else _mxfp8(seam[4])
        qkv = x8 @ _mx_weight(c["wqkv"], c["wqkv_scale"]).T
        qr[rows] = _bf(_rms_norm(_bf(qkv[:, :Q_RANK]), c["q_norm_weight"]))
        latent = _rms_norm(_bf(qkv[:, Q_RANK:]), c["kv_norm_weight"])
        cos, sin = _cos_sin(c["cos_sin"], call["positions"][rows])
        kv[rows] = torch.cat((latent[:, :NOPE], _rope(latent[:, NOPE:], cos, sin)), dim=-1)
    q_lat = _mxfp8(qr)
    q = _bf(q_lat @ _mx_weight(call["wqb"], call["wqb_scale"]).T).unflatten(-1, (-1, 512))
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    q = torch.cat((q[..., :NOPE], _rope(q[..., NOPE:], cos[:, None], sin[:, None])), dim=-1)
    cache = call["swa_cache"].clone()
    _write_records(cache, call["slots"], kv)
    streams, post, comb, pre = own[:4]
    outputs = {
        "q": q.bfloat16(),
        "residual_out": streams.bfloat16(),
        "post_out": post,
        "comb_out": comb,
        "pre_out": pre,
        "swa_cache": cache,
        "written_slots": call["slots"],
    }
    return outputs, normed, qr, q_lat, streams


def _key_table(slots, window_slots, window_lens, topk_slots, topk_lens):
    """(key_table, key_lens): each row's top-k rows (slot | 1 << 31) then its window slots, -1 past
    them or for a slot under 0; [its keys (0 for a pad row), its top-k rows]."""
    rows, width = window_slots.shape
    live = slots >= 0
    n_window = torch.where(live, window_lens.clamp(max=width), 0)
    n_topk = torch.where(live, topk_lens.clamp(max=TOPK), 0)
    n_keys = n_topk + n_window
    k = torch.arange(KEYS, device=slots.device)[None]
    window = window_slots.gather(1, (k - n_topk[:, None]).clamp(0, width - 1))
    table = torch.where((k < n_keys[:, None]) & (window >= 0), window, -1)
    top = topk_slots.gather(1, k.clamp(max=TOPK - 1).expand(rows, -1))
    top = torch.where(top >= 0, top | torch.iinfo(torch.int32).min, -1)
    table = torch.where(k < n_topk[:, None], top, table)
    return table.int(), torch.stack((n_keys, n_topk)).int()


def _index_query(call, q_lat, normed):
    """(index_q, index_q_scale, index_weights) of every row: the indexer's wq_b of the q latent to
    bf16, its rope dims turned (each turned value to bf16), through rope_tail_fake_quant_fp4_row (a
    32-group's FP4 at the power of two >= max(amax, 6 2^-126) / 6, to bf16) into FP4; weights_proj of
    the normed input to bf16, times index_weight_scale to bf16."""
    iq = _bf(q_lat @ _mx_weight(call["index_wq_b"], call["index_wq_b_scale"]).T)
    iq = iq.unflatten(-1, (INDEX_HEADS, INDEX_DIM))
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    cos, sin = cos[:, None], sin[:, None]
    even, odd = iq[..., ROPE::2], iq[..., ROPE + 1 :: 2]
    turned = torch.stack((_bf(even * cos - odd * sin), _bf(even * sin + odd * cos)), dim=-1).flatten(-2)
    groups = torch.cat((iq[..., :ROPE], turned), dim=-1).unflatten(-1, (-1, 32))
    code = _ceil_exp(groups.abs().amax(-1, keepdim=True).clamp(min=_FP4_AMAX_FLOOR) * _INV6)
    fake = _bf(_fp4_grid((groups * _pow2(254 - code)).clamp(-6, 6)) * _pow2(code)).flatten(-2)
    packed, codes = _fp4_pack(fake)
    m = q_lat.shape[0]
    scale = codes.new_zeros(m, 1, 4, 16, 4, dtype=torch.uint8)
    # [row, 0, group, head % 16, head // 16]; the head groups past the heads stay zero
    scale[:, 0, :, :, : INDEX_HEADS // 16] = (
        codes.permute(0, 2, 1).unflatten(-1, (-1, 16)).transpose(-1, -2).to(torch.uint8)
    )
    weights = _bf(_bf(normed @ call["index_weights_proj"].float().T) * call["index_weight_scale"])
    return packed.view(torch.int8), scale, weights.bfloat16()


def _query_groups(index_q, index_q_scale):
    """(bytes [rows, heads, 4, 16], codes [rows, heads, 4]) of an FP4 index query."""
    heads = torch.arange(INDEX_HEADS, device=index_q.device)
    codes = index_q_scale[:, 0][:, :, heads % 16, heads // 16].transpose(1, 2)
    return index_q.view(torch.uint8).unflatten(-1, (4, 16)), codes


def _shared_slots(slots):
    """The slots several rows write (SGLang's pad rows, every one at slot 0), whichever lands last."""
    values, counts = slots[slots >= 0].unique(return_counts=True)
    return values[counts > 1]


def _front_failures(outputs, expected, pools, fp4):
    """The failures of K1's own checks: its pools (``_pool_failure``) and its FP4 index query."""
    failures = {}
    for name, slots in pools:
        compressed = name == "comp_cache"
        unchecked = expected["collided_comp_slots"] if compressed else _shared_slots(expected[slots])
        if why := _pool_failure(outputs[name], expected[name], expected[slots], compressed, unchecked):
            failures[name] = why
    if fp4:
        heads = INDEX_HEADS // 16
        if outputs["index_q_scale"][..., heads:].any():
            failures["index_q_scale"] = "a head group past the heads holds a code"
        why = _fp4_failure(
            *_query_groups(outputs["index_q"], outputs["index_q_scale"]),
            *_query_groups(expected["index_q"], expected["index_q_scale"]),
        )
        if why:
            failures["index_q"] = why
    return failures


class _FrontReference(DistOpReference):
    """K1's check: the pools and the FP4 index query by their decoded values, the rest by the
    contract's bounds."""

    pools = (("swa_cache", "written_slots"),)
    fp4 = False

    def check(self, outputs, expected, schema):
        own = [name for name, _ in self.pools] + (["index_q", "index_q_scale"] if self.fp4 else [])
        failures = super().check({**outputs, **{k: expected[k] for k in own}}, expected, schema)
        return failures | _front_failures(outputs, expected, self.pools, self.fp4)


class AttnFrontReference(_FrontReference):
    def reference(self, calls, rank):
        """K1's outputs on rank, its key table, and its captures: the streams' mean (summed in order,
        then a quarter) at column block capture."""
        call = calls[rank]
        out, _, _, _, streams = _front(calls, rank, _sx8(calls[rank]))
        table, lens = _key_table(
            call["slots"], call["window_slots"], call["window_lens"], call["topk_slots"], call["topk_lens"]
        )
        captures = call["captures"].clone()
        if call["capture"] >= 0:
            mean = (((streams[:, 0] + streams[:, 1]) + streams[:, 2]) + streams[:, 3]) * 0.25
            captures[:, call["capture"] * HIDDEN : (call["capture"] + 1) * HIDDEN] = mean.to(captures.dtype)
        return out | {"key_table": table, "key_lens": lens, "captures": captures}


class IndexQueryAttnFrontReference(_FrontReference):
    fp4 = True

    def reference(self, calls, rank):
        """K1's outputs on rank, and every row's normed input, qr, index query and head weights."""
        out, normed, qr, q_lat, _ = _front(calls, rank)
        index_q, index_q_scale, weights = _index_query(calls[rank], q_lat, normed)
        return out | {
            "normed": normed.bfloat16(),
            "qr": qr.bfloat16(),
            "index_q": index_q,
            "index_q_scale": index_q_scale,
            "index_weights": weights,
        }


def _compress(call, normed):
    """The compressor's writes: (kv_ring, comp_cache, index_k, index_k_scale, written comp slots,
    written index slots, comp slots several rows write), as flash_c2_decode_kernel (ratio 2) or
    flash_c1_decode_kernel (ratio 1) and flash_index_k_split_kernel leave them."""
    ring, cache = call["kv_ring"].clone(), call["comp_cache"].clone()
    index_k, index_k_scale = call["index_k"].clone(), call["index_k_scale"].clone()
    ratio = call.get("ratio", 2)
    proj = normed @ call["comp_weight"].float().T
    if ratio == 1:
        proj = _bf(proj)  # wkv's bf16 output
    kv, score = proj[:, :512], proj[:, 512:]
    size, per_request = call["ring_size"], call["rows_per_request"]
    positions, requests = call["positions"].tolist(), call["req_indices"].tolist()
    locs, index_slots = call["comp_slots"].tolist(), call["index_slots"].tolist()
    freqs = call["comp_freqs"].float()
    device = normed.device
    written, keyed = [], []
    for t, (pos, req, loc, at) in enumerate(zip(positions, requests, locs, index_slots)):
        if loc == 0:  # a pad row
            continue
        if ratio == 1:
            latent = _bf(_rms_norm(kv[t], call["comp_norm_weight"], call["comp_eps"]))
            rope_at, slot, key_at = pos, loc, pos
        else:
            if pos % 2 == 0:
                ring[req * size + pos % size] = proj[t]
                continue
            if per_request > 1 and t % per_request:
                k0, s0 = kv[t - 1], score[t - 1]
            else:
                other = call["kv_ring"][req * size + (pos - 1) % size].float()
                k0, s0 = other[:512], other[512:]
            w = torch.sigmoid(s0 - score[t])
            latent = _bf(_rms_norm(_bf(k0 * w + kv[t] * (1 - w)), call["comp_norm_weight"], call["comp_eps"]))
            rope_at, slot, key_at = pos - 1, loc >> 1, pos & ~1
        cos, sin = freqs[rope_at, 0::2], freqs[rope_at, 1::2]
        even, odd = latent[NOPE::2], latent[NOPE + 1 :: 2]
        turned = torch.stack((_bf(even * cos - odd * sin), _bf(even * sin + odd * cos)), dim=-1).flatten()
        values = torch.cat((latent[:NOPE], turned)).unflatten(-1, (-1, 16))
        # fake_quant_compressed_kv: a 16-group on the E2M1 grid at its E4M3 scale
        scale = (values.abs().amax(-1, keepdim=True) * (1.0 / 6)).clamp(2.0**-9, 448.0)
        scale = scale.to(torch.float8_e4m3fn).float()
        values = (_fp4_grid((values / scale).clamp(-6, 6)) * scale).flatten()
        _write_records(cache, torch.tensor([slot], device=device), values[None])
        written.append(slot)
        if at > 0:
            k = _bf(latent @ call["wk"].float().T)
            k = _bf(_rms_norm(k, call["k_norm_weight"], call["k_norm_eps"]))
            cos, sin = freqs[key_at, 0::2], freqs[key_at, 1::2]
            even, odd = k[ROPE::2], k[ROPE + 1 :: 2]
            turned = torch.stack((_bf(even * cos - odd * sin), _bf(even * sin + odd * cos)), dim=-1).flatten()
            groups = torch.cat((k[:ROPE], turned)).unflatten(-1, (-1, 32))
            code = _ceil_exp(groups.abs().amax(-1, keepdim=True).clamp(min=_FP4_AMAX_FLOOR) * _INV6)
            fake = (_fp4_grid((groups * _pow2(254 - code)).clamp(-6, 6)) * _pow2(code)).flatten()
            packed, codes = _fp4_pack(fake)
            page, key = divmod(at, PLANE_PAGE)
            index_k[page, 0, :, key] = packed.view(4, 16)
            index_k_scale[page, 0, :, (key % 16) * 4 + key // 16] = codes.to(torch.uint8)
            keyed.append(at)
    as_tensor = lambda v: torch.tensor(v or [-1], dtype=torch.int64, device=device)  # noqa: E731
    collided = sorted({s for s in written if written.count(s) > 1})
    return ring, cache, index_k, index_k_scale, as_tensor(written), as_tensor(keyed), as_tensor(collided)


def _plane_failure(outputs, expected, keyed):
    """Why the index plane is not the reference's, or None: each written key within an FP4 step
    (``_fp4_failure``), every other byte exact."""
    keyed = keyed[keyed >= 0]
    page, key = keyed // PLANE_PAGE, keyed % PLANE_PAGE
    payload_mask = torch.ones_like(expected["index_k"], dtype=torch.bool)
    payload_mask[page, 0, :, key] = False
    scale_mask = torch.ones_like(expected["index_k_scale"], dtype=torch.bool)
    column = (key % 16) * 4 + key // 16
    scale_mask[page, 0, :, column] = False
    if not (
        outputs["index_k"][payload_mask].equal(expected["index_k"][payload_mask])
        and outputs["index_k_scale"][scale_mask].equal(expected["index_k_scale"][scale_mask])
    ):
        return "a byte no row writes changed"
    if not len(keyed):
        return None

    def groups(o):
        codes = o["index_k_scale"][page, 0].gather(2, column[:, None, None].expand(-1, 4, 1))
        return o["index_k"][page, 0, :, key], codes.squeeze(-1)

    return _fp4_failure(*groups(outputs), *groups(expected))


class CompressAttnFrontReference(_FrontReference):
    pools = (("swa_cache", "written_slots"), ("comp_cache", "written_comp_slots"))
    fp4 = True

    def reference(self, calls, rank):
        """deepseek_v41_flash_index_query_attn_front's, and the compressor's writes."""
        call = calls[rank]
        out, normed, qr, q_lat, _ = _front(calls, rank)
        index_q, index_q_scale, weights = _index_query(call, q_lat, normed)
        ring, cache, index_k, index_k_scale, written, keyed, collided = _compress(call, normed)
        return out | {
            "normed": normed.bfloat16(),
            "qr": qr.bfloat16(),
            "index_q": index_q,
            "index_q_scale": index_q_scale,
            "index_weights": weights,
            "kv_ring": ring,
            "comp_cache": cache,
            "index_k": index_k,
            "index_k_scale": index_k_scale,
            "written_comp_slots": written,
            "written_index_slots": keyed,
            "collided_comp_slots": collided,
        }

    def check(self, outputs, expected, schema):
        failures = super().check(
            {**outputs, "index_k": expected["index_k"], "index_k_scale": expected["index_k_scale"]},
            expected,
            schema,
        )
        if why := _plane_failure(outputs, expected, expected["written_index_slots"]):
            failures["index_k"] = why
        return failures


# ---------------------------------------------------------------- K2
def _attention(call, table, lens):
    """This rank's attention output on every row before the group's sum: each head over the keys
    its row reads (a top-k row, bit 31 set, in comp_cache; a window slot in swa_cache; -1 none),
    softmax(q . k / sqrt(512)) with the head's sink in the denominator, to bf16, the rope dims turned
    back, to bf16, in MXFP8; each group's eight heads through wo_a to bf16, in MXFP8 through wo_b to bf16."""
    q = call["q"].float()
    rows, heads = q.shape[:2]
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    sink = call["sink"].float()
    heads_out = q.new_zeros(rows, heads, 512)
    for t in range(rows):
        keys = table[t, : int(lens[0, t])].long()
        keys = keys[keys != -1]
        is_top = keys < 0
        slots = keys & 0x7FFFFFFF
        values = q.new_empty(len(keys), 512)
        if is_top.any():
            values[is_top] = _record_values(call["comp_cache"], slots[is_top])
        if (~is_top).any():
            values[~is_top] = _record_values(call["swa_cache"], slots[~is_top])
        scores = q[t] @ values.T * 512**-0.5
        top = torch.maximum(scores.amax(-1), sink) if len(keys) else sink
        p = (scores - top[:, None]).exp()
        total = p.sum(-1) + (sink - top).exp()
        o = _bf(p @ values / total[:, None])
        heads_out[t] = torch.cat((o[:, :NOPE], _bf(_rope(o[:, NOPE:], cos[t], -sin[t]))), dim=-1)
    woa = _mx_weight(call["woa"], call["woa_scale"])
    # each head's output in MXFP8 (a 32-group a scale), wo_a's input
    groups = _mxfp8(heads_out).flatten(1).unflatten(-1, (-1, 8 * 512))
    y = torch.cat([groups[:, g] @ woa[g * 1024 : (g + 1) * 1024].T for g in range(groups.shape[1])], dim=-1)
    return _bf(_mxfp8(_bf(y)) @ _mx_weight(call["wob"], call["wob_scale"]).T)


def _routed(call, x, e):
    """Routed expert e's output on rows x (MXFP8 at aiter's rule): down(MXFP8(bf16(min(gate, 10)
    sigmoid(min(gate, 10)) clamp(up, -10, 10)))), each MXFP4 weight at its E8M0 scales, over the
    expert's real intermediate on this rank (the padding past it unread)."""
    real = MOE_INTER // call["tp_size"]
    gate, up = (x @ mxfp4_weight(call["w13"][e], call["w13_scale"][e]).T).chunk(2, dim=-1)
    gate, up = gate[:, :real].clamp(max=_LIMIT), up[:, :real].clamp(-_LIMIT, _LIMIT)
    mid = _mxfp8(_bf(gate * torch.sigmoid(gate) * up), floor=1e-10, lowest=1, by_reciprocal=True)
    return mid @ mxfp4_weight(call["w2"][e], call["w2_scale"][e])[:, :real].T


def _routes(call, logits):
    """(ids, weights) of each row's topk experts by score plus correction_bias (aiter's order), and of its other
    route, the topk-th swapped for the next: each set's weights its scores renormalized, times 1.5."""
    rows, topk = logits.shape[0], call["topk"]
    ranked = DeepseekV4RouterReference().reference(
        router_logits=logits,
        correction_bias=call["correction_bias"],
        topk_ids=torch.empty(rows, topk + 1, dtype=torch.int32, device=logits.device),
        n_shared=0,
        renormalize=False,
    )
    scores, order = ranked["topk_weights"], ranked["topk_ids"].long()
    routes = []
    places = torch.arange(topk + 1, device=logits.device)
    for keep in (places[:topk], torch.cat((places[: topk - 1], places[topk:]))):
        ids, weights = order[:, keep], scores[:, keep]
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-20) * _ROUTED_SCALE
        routes.append((ids, weights))
    return routes


def _routed_sum(call, x_routed, ids, weights):
    """Each pick's output times its weight to bf16, added in pick order to bf16."""
    out = x_routed.new_zeros(x_routed.shape[0], HIDDEN)
    for j in range(ids.shape[1]):
        for e in ids[:, j].unique().tolist():
            picked = ids[:, j] == e
            down = _routed(call, x_routed[picked], e)
            out[picked] = _bf(out[picked] + _bf(down * weights[picked, j, None]))
    return out


def _moe(call, x):
    """(This rank's MoE output on x before the group's sum, its rows of near-tie routes, their output on the
    other route): router logits in f32, sqrt(softplus) scores, the topk experts by score plus correction_bias
    (aiter's order), their weights the renormalized scores times 1.5; each pick's output times its weight to
    bf16, added in pick order to bf16; plus the shared expert (vLLM's MXFP8, gate and up to bf16,
    min(gate, 10) to bf16, silu to bf16, times clamp(up, -10, 10) to bf16, down to bf16), to bf16."""
    logits = x @ call["router_weight"].float().T
    (ids, weights), (other_ids, other_weights) = _routes(call, logits)
    x_routed = _mxfp8(x, floor=1e-10, lowest=1, by_reciprocal=True)
    out = _routed_sum(call, x_routed, ids, weights)
    gate_up = _mxfp8(x) @ _mx_weight(call["shared_gate_up"], call["shared_gate_up_scale"]).T
    gate, up = _bf(gate_up).chunk(2, dim=-1)
    gate = _bf(gate.clamp(max=_LIMIT))
    mid = _bf(_bf(gate * torch.sigmoid(gate)) * up.clamp(-_LIMIT, _LIMIT))
    shared = _bf(_mxfp8(mid) @ _mx_weight(call["shared_down"], call["shared_down_scale"]).T)
    ambiguous = _ambiguous(call, logits)
    other = out.clone()
    if ambiguous.any():
        rows = ambiguous
        other[rows] = _routed_sum(call, x_routed[rows], other_ids[rows], other_weights[rows])
    return _bf(out + shared), ambiguous, _bf(other + shared)


def _ambiguous(call, logits):
    """Each row whose topk-th and next expert's biased scores are within _ROUTE_WIDTH of its top
    score: its input a bf16 step off (the attention's p in bf16) may route it either way."""
    scores = torch.where(logits > 20, logits, torch.nn.functional.softplus(logits)).sqrt()
    biased = (scores + call["correction_bias"].float()).topk(call["topk"] + 1, dim=-1).values
    return biased[:, -2] - biased[:, -1] <= _ROUTE_WIDTH * biased[:, 0].abs()


def _attn_ffn(calls, rank, tables, sharded=False):
    """K2 on rank: the group's attention outputs summed in rank order to bf16, folded into each
    seam's streams; the group's MoE outputs on the seams' normed inputs summed in rank order.
    ``sharded``: the FFN seam column-sharded (shard_out), each slice's streams its owner's."""
    call = calls[rank]
    device = call["residual"].device
    attention = _bf(sum(_attention(c, *tables[q]).to(device) for q, c in enumerate(calls)))
    owners = _owners(call, len(calls))
    if owners[0][0] is None:
        # every rank's seam takes every row: each rank's MoE on its own seam's input
        span = HIDDEN // len(calls)
        slices = [(c, slice(r * span, (r + 1) * span)) for r, c in enumerate(calls)] if sharded else None
        seams = [_seam(c, attention, True, slices) for c in calls]
        moes = [_moe(c, s[4]) for c, s in zip(calls, seams)]
        own, mine = seams[rank], slice(None)
    else:
        x = torch.empty(attention.shape, device=device)
        for q, rows in owners:
            seam = _seam(calls[q], attention[rows], True)
            x[rows] = seam[4]
            if q == rank:
                own, mine = seam, rows
        moes = [_moe(c, x) for c in calls]
    # out's summands: this rank's partial, which the next layer's call sums, or every rank's in rank order
    summands = [moes[rank]] if call.get("out_partial") and owners[0][0] is None else moes
    out = _bf(sum(o.to(device) for o, _, _ in summands))[mine]
    # each summand on its route and on its other one, and whether it may take the other (its rank's near tie)
    partials = torch.stack([torch.stack((o, other), 1).to(device) for o, _, other in summands], 1)
    flips = torch.stack([a.to(device) for _, a, _ in summands], 1)
    streams, post, comb, pre = own[:4]
    return {
        "route_partials": partials[mine],
        "route_flips": flips[mine],
        "out": out.bfloat16(),
        "residual_out": streams.bfloat16(),
        "post_out": post,
        "comb_out": comb,
        "pre_out": pre,
    }


def _nearer_route(got, expected):
    """expected's out, each row the sum nearest got's of its summands' admissible routes: a summand (a rank's MoE)
    of a near tie (``_ambiguous``: its input a bf16 step off may route it either way) on its route or its other
    one, each rank's its own, summed in rank order to bf16 as out is; the bounds then hold the row to that sum."""
    partials, flips, want = expected["route_partials"], expected["route_flips"], expected["out"]
    got = got.float()
    best, off = want, (got - want.float()).abs().amax(-1)
    for routes in itertools.product((0, 1), repeat=flips.shape[1]):
        others = torch.tensor(routes, dtype=torch.bool, device=flips.device)
        admitted = (flips | ~others).all(-1)
        if not any(routes) or not bool(admitted.any()):
            continue
        total = _bf(sum(partials[:, q, r] for q, r in enumerate(routes))).to(want.dtype)
        gap = (got - total.float()).abs().amax(-1)
        take = admitted & (gap < off)
        best, off = torch.where(take[:, None], total, best), torch.where(take, gap, off)
    return best


class _FfnReference(DistOpReference):
    """K2's check: every output by the bounds; a row of a near-tie route (``_ambiguous``) on its ranks' admissible
    routes, whichever sum is nearest the kernel's (``_nearer_route``)."""

    def check(self, outputs, expected, schema):
        return super().check(outputs, {**expected, "out": _nearer_route(outputs["out"], expected)}, schema)


class AttnFfnReference(_FfnReference):
    def reference(self, calls, rank):
        """K2's outputs on rank, each rank's attention on its key table."""
        return _attn_ffn(calls, rank, [(c["key_table"], c["key_lens"]) for c in calls])


class IndexAttnFfnReference(_FfnReference):
    def reference(self, calls, rank):
        """K2's outputs on rank, each rank's attention on the key table its rows' slots, windows and
        top-k rows make (deepseek_v41_flash_attn_front's)."""
        tables = [
            _key_table(c["slots"], c["window_slots"], c["window_lens"], c["topk_slots"], c["topk_lens"])
            for c in calls
        ]
        return _attn_ffn(calls, rank, tables)


# ---------------------------------------------------------------- K2i
def _query_values(index_q, index_q_scale):
    """[rows, heads, 128] float32: an FP4 index query decoded."""
    groups, codes = _query_groups(index_q, index_q_scale)
    return (_fp4_values(groups) * _pow2(codes)[..., None]).flatten(-2)


def _plane_keys(index_k, index_k_scale, page8, slots):
    """[len(slots), 128] float32: the FP4 index plane's keys at slots (page slots // 64, key slots %
    64), decoded. A 64-row page holds 4 groups' bytes [group][key][16 B], their codes [group][(key %
    16) 4 + key // 16]; in aiter's row-group pages (page8) 8 sub-pages of 8 keys, each its bytes
    [key % 4][group][key // 4][16 B], its codes [group][key]."""
    pages = index_k.shape[0]
    payload, scales = index_k.reshape(pages, -1), index_k_scale.reshape(pages, -1)
    slots = slots.long()
    page, key = slots // PLANE_PAGE, slots % PLANE_PAGE
    group = torch.arange(4, device=slots.device)
    byte = torch.arange(16, device=slots.device)
    if page8:
        sub, k = (key // 8)[:, None], (key % 8)[:, None]
        at = (sub * 512 + (k % 4) * 128 + group * 32 + (k // 4) * 16)[..., None] + byte
        code_at = sub * 32 + group * 8 + k
    else:
        at = (group * 1024 + key[:, None] * 16)[..., None] + byte
        code_at = group * 64 + ((key % 16) * 4 + key // 16)[:, None]
    codes = payload[page[:, None, None], at]
    return (_fp4_values(codes) * _pow2(scales[page[:, None], code_at])[..., None]).flatten(1)


def _logits(call, slots, valid):
    """[rows, columns] float32: each row's score of the key at each valid column's slot (0 where
    not valid): the heads' index weights times relu(query head . key), summed."""
    q = _query_values(call["index_q"], call["index_q_scale"])
    weights = call["index_weights"].float()
    logits = q.new_zeros(valid.shape)
    for t in range(valid.shape[0]):
        columns = valid[t].nonzero().flatten()
        if len(columns):
            keys = _plane_keys(call["index_k"], call["index_k_scale"], call["page8"], slots[t, columns])
            logits[t, columns] = weights[t] @ (q[t] @ keys.T).relu()
    return logits


class _LogitsReference(OpReference):
    """The scores' check on the valid columns alone: the kernel writes no others."""

    def check(self, outputs, expected, schema):
        valid = expected["valid"]
        logits = torch.where(valid, outputs["logits"], expected["logits"])
        return super().check({**outputs, "logits": logits}, expected, schema)


class IndexLogitsReference(_LogitsReference):
    def reference(self, **call):
        """logits: each row's score of column p, key p % 64 of page_table[owner, p // 64] (owner: the
        first row of the row's request, whose page table its rows share), for p below seq_lens where
        the row sees more than TOPK columns (valid)."""
        page_table, seq_lens = call["page_table"], call["seq_lens"]
        rows, dev = page_table.shape[0], page_table.device
        out = call.get("logits")
        cols = out.shape[1] if out is not None else page_table.shape[1] * PLANE_PAGE
        row = torch.arange(rows, device=dev)
        owners = row - row % call["rows_per_request"]
        # the columns any row sees, of the logits' (the server's are as wide as its longest context)
        seen = min(int(seq_lens.max()), cols)
        p = torch.arange(seen, device=dev)
        slots = page_table.long()[owners[:, None], p // PLANE_PAGE] * PLANE_PAGE + p % PLANE_PAGE
        logits = torch.zeros(rows, cols, dtype=torch.float32, device=dev)
        valid = torch.zeros(rows, cols, dtype=torch.bool, device=dev)
        valid[:, :seen] = (p < seq_lens[:, None]) & (seq_lens[:, None] > TOPK)
        logits[:, :seen] = _logits(call, slots, valid[:, :seen])
        return {"logits": logits, "valid": valid}


def walk_plan(seq_lens, rows_per_request, ctas=PLAN_CTAS):
    """The FULL index layers' walk plan [ctas, 4] of seq_lens (a list): pieces of at most WALK_ROWS
    adjacent rows of one request, each needing its rows' most chunks (0 for a row seeing TOPK
    columns or fewer); every piece split into tasks of the smallest width whose tasks fit ctas, a
    row (lead, span, ch0, ch1) a task in piece order; zeros past the last."""
    pieces = []  # [first row, rows, chunks]
    for t, bound in enumerate(seq_lens):
        if t % rows_per_request == 0:
            run_first = t
        if (t - run_first) % WALK_ROWS == 0:
            pieces.append([t, 0, 0])
        pieces[-1][1] += 1
        pieces[-1][2] = max(pieces[-1][2], -(-bound // CHUNK) if bound > TOPK else 0)
    total = sum(need for *_, need in pieces)
    alive = sum(need > 0 for *_, need in pieces)
    lo = max(-(-total // ctas), 1)
    hi = max(-(-total // max(ctas - alive, 1)), lo)
    width = next((w for w in range(lo, hi + 1) if sum(-(-n // w) for *_, n in pieces) <= ctas), lo)
    plan = [[0, 0, 0, 0] for _ in range(ctas)]
    j = 0
    for first, span, need in pieces:
        tasks = -(-need // width)
        for i in range(tasks):
            if j < ctas:
                plan[j] = [first, span, i * need // tasks, (i + 1) * need // tasks]
            j += 1
    return plan


class IndexWalkPlanReference(OpReference):
    def reference(self, **call):
        """walk_plan: ``walk_plan`` of seq_lens."""
        seq_lens = call["seq_lens"]
        plan = walk_plan(seq_lens.tolist(), call["rows_per_request"])
        return {"walk_plan": torch.tensor(plan, dtype=torch.int32, device=seq_lens.device)}


# ---------------------------------------------------------------- a layer as one launch
# a row's top-512 near a tie, relative to its top score: the launch's own index query and head weights, each within
# its bounds of the reference's (an FP4 step, a bf16 step), score each column this close
_SELECT_WIDTH = 2.0**-4


def _k2_call(call, front):
    """A fused layer's K2 part's call on one rank: its K1 part's outputs (``front``) in, the FFN seam's weights
    by K2's names, the pools as K1's writes left them."""
    return {
        **call,
        "q": front["q"],
        "residual": front["residual_out"],
        "post": front["post_out"],
        "comb": front["comb_out"],
        "pre": front["pre_out"],
        "swa_cache": front["swa_cache"],
        "hc_fn": call["ffn_hc_fn"],
        "hc_scale": call["ffn_hc_scale"],
        "hc_base": call["ffn_hc_base"],
        "norm_weight": call["ffn_norm_weight"],
        "token_parallel": False,
    }


def _shards(call, tp):
    """Whether a fused call's FFN seam shards residual_out (shard_out, as the kernel takes it)."""
    rows = call["positions"].shape[0]
    return bool(call.get("shard_out") and call.get("out_partial") and tp > 1 and rows <= SHARD_ROWS)


def _every_rank(tensor, ranks):
    """``tensor`` as each rank of the group holds it, in rank order: the group's ranks check a launch together.
    Outside a group of ``ranks`` (a check on one process), this rank's for every rank."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() != ranks:
        return [tensor] * ranks
    held = [torch.empty_like(tensor) for _ in range(ranks)]
    dist.all_gather(held, tensor.contiguous())
    return held


class _LayerReference(DistOpReference):
    """A fused layer's check: K1's pools by their decoded values, the K2 outputs by the bounds, residual_out on
    this rank's columns where the call shards it (shard_out). Where the layer selects its top-k, its K2 outputs
    are those of the launch's own selections (``k2_on``), every rank's (a row's attention sums every rank's heads,
    and ranks of different inputs select differently): each rank's selection check admits its own. A row of a
    near-tie route: out on its ranks' admissible routes (``_nearer_route``)."""

    pools = (("swa_cache", "written_slots"),)

    def check(self, outputs, expected, schema):
        if "k2_on" in expected:
            selections = _every_rank(outputs["topk_slots"], int(expected["ranks"]))
            expected = {**expected, **expected["k2_on"](selections)}
        expected = {**expected, "out": _nearer_route(outputs["out"], expected)}
        got = dict(outputs)
        if expected.get("shard_columns") is not None:
            # this rank writes its own columns of residual_out
            lo, hi = expected["shard_columns"].tolist()
            residual = expected["residual_out"].clone()
            residual[..., lo:hi] = outputs["residual_out"][..., lo:hi]
            got["residual_out"] = residual
        exact = [name for name, _ in self.pools] + [n for n in self.selected if n in outputs]
        failures = super().check({**got, **{k: expected[k] for k in exact}}, expected, schema)
        failures |= _front_failures(outputs, expected, self.pools, False)
        failures |= self._selection_failures(outputs, expected)
        return failures

    selected = ()

    def _selection_failures(self, outputs, expected):
        return {}

    def _layer(self, calls, rank, selections=None, comps=None):
        """The layer on rank: each rank's K1 part, its K2 part on its rows' keys (its selection's top-k where
        ``selections`` gives one), the pools of K1's and the compressor's writes."""
        tp = len(calls)
        fronts = [_front(calls, r, _sx8(calls[r])) for r in range(tp)]
        k2s, tables = [], []
        for r, c in enumerate(calls):
            k2 = _k2_call(c, fronts[r][0])
            topk = c["topk_slots"] if selections is None else selections[r][1]
            if comps is not None:
                k2["comp_cache"] = comps[r][1]
            k2s.append(k2)
            tables.append(_key_table(c["slots"], c["window_slots"], c["window_lens"], topk, c["topk_lens"]))
        call = calls[rank]
        out = _attn_ffn(k2s, rank, tables, _shards(call, tp))
        expected = {**out, **{k: fronts[rank][0][k] for k in ("swa_cache", "written_slots")}}
        unsure = torch.zeros_like(expected["route_flips"][:, 0])
        if selections is not None:
            # a row reading fewer than it selected reads some of them, in no particular order
            selected = (selections[rank][0] >= 0).sum(-1)
            unsure = selections[rank][2] | (call["topk_lens"].long() < selected)

            def k2_on(selections):
                """The K2 outputs on rank of each rank's rows reading its top-k slots in ``selections`` (a launch's,
                in rank order)."""
                own = [s.to(c["slots"].device) for c, s in zip(calls, selections)]
                tables = [
                    _key_table(c["slots"], c["window_slots"], c["window_lens"], s, c["topk_lens"])
                    for c, s in zip(calls, own)
                ]
                return _attn_ffn(k2s, rank, tables, _shards(call, tp))

            expected["k2_on"] = k2_on
            expected["ranks"] = torch.tensor(tp)
        expected["unsure_rows"] = unsure
        if _shards(call, tp):
            span = HIDDEN // tp
            expected["shard_columns"] = torch.tensor([rank * span, (rank + 1) * span])
        return expected, fronts[rank]


class LayerReference(_LayerReference):
    def reference(self, calls, rank):
        """The layer's outputs on rank, and its captures: the attention seam's streams' mean (summed in order,
        then a quarter) at column block capture."""
        call = calls[rank]
        expected, front = self._layer(calls, rank)
        streams = front[4]
        captures = call["captures"].clone()
        if call["capture"] >= 0:
            mean = (((streams[:, 0] + streams[:, 1]) + streams[:, 2]) + streams[:, 3]) * 0.25
            captures[:, call["capture"] * HIDDEN : (call["capture"] + 1) * HIDDEN] = mean.to(captures.dtype)
        return expected | {"captures": captures}


def _row_pages(call):
    """Each row's page table: its request's first row's, which its rows share."""
    page_table = call["page_table"].long()
    owners = torch.arange(page_table.shape[0], device=page_table.device)
    return page_table[owners - owners % call["rows_per_request"]]


def _scores(call, plane, query):
    """[rows, columns] float32: each row's index scores of the columns it sees where it sees more than TOPK (else 0:
    every column is taken)."""
    seq_lens = call["seq_lens"]
    seen = int(seq_lens.max())
    p = torch.arange(seen, device=seq_lens.device)
    slots = _row_pages(call)[:, p // PLANE_PAGE] * PLANE_PAGE + p % PLANE_PAGE
    valid = (p < seq_lens[:, None]) & (seq_lens[:, None] > TOPK)
    scored = {
        "index_q": query[0],
        "index_q_scale": query[1],
        "index_weights": query[2],
        "index_k": plane[0],
        "index_k_scale": plane[1],
        "page8": call["page8"],
    }
    return _logits(scored, slots, valid)


def _select(call, logits):
    """(topk_raw, topk_slots, near-tie rows): each row's top-TOPK columns by score (every column, in order, for a row
    seeing TOPK or fewer), their slots in its page table, -1 past them."""
    # a selected column's slot is in the row's own page table row (its scores read its request's first row's)
    page_table, seq_lens = call["page_table"].long(), call["seq_lens"].tolist()
    rows, dev = page_table.shape[0], page_table.device
    raw = torch.full((rows, TOPK), -1, dtype=torch.int64, device=dev)
    unsure = torch.zeros(rows, dtype=torch.bool, device=dev)
    for t, n in enumerate(seq_lens):
        if n <= TOPK:
            cols = torch.arange(n, device=dev)
        else:
            top = logits[t, :n].topk(TOPK + 1)
            cols = top.indices[:TOPK]
            unsure[t] = top.values[TOPK - 1] - top.values[TOPK] <= _SELECT_WIDTH * logits[t, :n].abs().max()
        raw[t, : len(cols)] = cols
    live = raw >= 0
    pages = page_table.gather(1, (raw.clamp(min=0) // PLANE_PAGE))
    slots = torch.where(live, pages * PLANE_PAGE + raw % PLANE_PAGE, -1)
    return raw.int(), slots.int(), unsure


class _IndexLayerReference(_LayerReference):
    """Its top-k by set: a row's selected columns (any order) the reference's, a near tie's any columns scoring at
    least its TOPK-th less the tie's width; each slot its column's in the page table."""

    selected = ("topk_raw", "topk_slots")

    @staticmethod
    def _on_launch_plane(outputs, expected):
        """The selection on the plane the launch's compressor wrote (each key within an FP4 step of the
        reference's, so the columns of the step's keys score that close): a row selecting otherwise than on
        the reference's plane unsure, its selection checked against the near tie on the launch's plane."""
        call = {
            "page_table": expected["page_table"],
            "seq_lens": expected["seq_lens"],
            "rows_per_request": int(expected["rows_per_request"]),
            "page8": bool(expected["page8"]),
        }
        query = (expected["index_q"], expected["index_q_scale"], expected["index_weights"])
        scores = _scores(call, (outputs["index_k"], outputs["index_k_scale"]), query)
        raw, _, unsure = _select(call, scores)
        moved = torch.tensor(
            [set(a.tolist()) != set(b.tolist()) for a, b in zip(raw.long(), expected["topk_raw"].long())],
            device=unsure.device,
        )
        unsure = unsure | moved
        return {
            **expected,
            "topk_raw": raw,
            "scores": scores,
            "unsure_rows": expected["unsure_rows"] | unsure,
        }

    def _selection_failures(self, outputs, expected):
        got_raw, got_slots = outputs["topk_raw"].long(), outputs["topk_slots"].long()
        page_table = expected["page_table"].long()
        for t in range(got_raw.shape[0]):
            want = expected["topk_raw"][t].long()
            n = int((want >= 0).sum())
            mine = got_raw[t]
            if int((mine >= 0).sum()) != n or (mine[n:] != -1).any():
                return {"topk_raw": f"row {t}: {int((mine >= 0).sum())} columns, want {n}"}
            cols = mine[:n]
            if (cols >= int(expected["seq_lens"][t])).any():
                return {"topk_raw": f"row {t}: a column past its seq_lens"}
            if not bool(expected["unsure_rows"][t]):
                if not torch.equal(cols.sort().values, want[:n].sort().values):
                    return {"topk_raw": f"row {t}: another set of columns"}
            else:
                scores = expected["scores"][t]
                floor = (
                    scores[want[:n]].min()
                    - _SELECT_WIDTH * scores[: int(expected["seq_lens"][t])].abs().max()
                )
                low = scores[cols] < floor
                if cols.unique().numel() != n or low.any():
                    return {"topk_raw": f"row {t}: a column below the near tie"}
            slots = page_table[t, cols // PLANE_PAGE] * PLANE_PAGE + cols % PLANE_PAGE
            if not torch.equal(got_slots[t, :n], slots) or (got_slots[t, n:] != -1).any():
                return {"topk_slots": f"row {t}: a slot not its column's"}
        return {}

    def _selections(self, calls, comps=None):
        """Each rank's (topk_raw, topk_slots, near-tie rows, scores, index query), on its own index query and the
        plane (as the compressor left it, ``comps``)."""
        out = []
        for r, c in enumerate(calls):
            _, normed, _, q_lat, _ = _front(calls, r, _sx8(c))
            query = _index_query(c, q_lat, normed)
            plane = (c["index_k"], c["index_k_scale"]) if comps is None else (comps[r][2], comps[r][3])
            scores = _scores(c, plane, query)
            out.append((*_select(c, scores), scores, query))
        return out

    @staticmethod
    def _selected(calls, rank, selection) -> dict:
        """The expected entries of rank's selection, and what its check reads."""
        raw, slots, _, scores, query = selection
        call = calls[rank]
        return {
            "topk_raw": raw,
            "topk_slots": slots,
            "scores": scores,
            "page_table": call["page_table"],
            "seq_lens": call["seq_lens"],
            "rows_per_request": torch.tensor(call["rows_per_request"]),
            "page8": torch.tensor(bool(call["page8"])),
            "index_q": query[0],
            "index_q_scale": query[1],
            "index_weights": query[2],
        }


class IndexLayerReference(_IndexLayerReference):
    def reference(self, calls, rank):
        """The layer's outputs on rank, its K2 part on the top-k it selected."""
        selections = self._selections(calls)
        expected, _ = self._layer(calls, rank, selections)
        return expected | self._selected(calls, rank, selections[rank])


class CompressIndexLayerReference(_IndexLayerReference):
    pools = (("swa_cache", "written_slots"), ("comp_cache", "written_comp_slots"))

    def reference(self, calls, rank):
        """deepseek_v41_flash_index_layer's, its compressor's writes made first: the plane its scores read, the compressed
        rows its attention reads."""
        comps = [_compress(c, _front(calls, r)[1]) for r, c in enumerate(calls)]
        selections = self._selections(calls, comps)
        expected, _ = self._layer(calls, rank, selections, comps)
        ring, cache, index_k, index_k_scale, written, keyed, collided = comps[rank]
        return (
            expected
            | self._selected(calls, rank, selections[rank])
            | {
                "kv_ring": ring,
                "comp_cache": cache,
                "index_k": index_k,
                "index_k_scale": index_k_scale,
                "written_comp_slots": written,
                "written_index_slots": keyed,
                "collided_comp_slots": collided,
            }
        )

    def check(self, outputs, expected, schema):
        expected = self._on_launch_plane(outputs, expected)
        failures = super().check(
            {**outputs, "index_k": expected["index_k"], "index_k_scale": expected["index_k_scale"]},
            expected,
            schema,
        )
        if why := _plane_failure(outputs, expected, expected["written_index_slots"]):
            failures["index_k"] = why
        return failures


# ---------------------------------------------------------------- an owed post fused into its reader
def _settled(call):
    """The streams the owed post settles, each step an FMA in f32 as SGLang's mhc_post sums them, rounded to bf16."""
    x, r = call["x"].float(), call["residual"].float()
    post, comb = call["post"].float(), call["comb"].float()
    hc = r.shape[1]
    out = []
    for k in range(hc):
        v = torch.addcmul(r[:, 0] * comb[:, 0, k, None], x, post[:, k, None])
        for j in range(1, hc):
            v = torch.addcmul(v, r[:, j], comb[:, j, k, None])
        out.append(v)
    return _bf(torch.stack(out, 1))


def _combined(streams, pre):
    """mhc_combine: the rounded streams weighted by pre, summed in f32, rounded to bf16."""
    return _bf((pre.float()[:, :, None] * streams.float()).sum(1))


class PostCombineReference(OpReference):
    def reference(self, **call):
        """residual_out: the settled streams; combined: their combine by pre."""
        streams = _settled(call)
        return {"residual_out": streams, "combined": _combined(streams, call["pre"])}


class PostGateReference(OpReference):
    def reference(self, **call):
        """out: SGLang's engram_gate (its torch path) on the settled streams."""
        h = _settled(call).float()
        hc, dim = h.shape[1:]
        key, value = call["kv"].float().split([hc * dim, dim], dim=-1)
        key = key.unflatten(-1, (hc, dim))
        weight = call["q_weight"].float() * call["k_weight"].float()
        eps = call["eps"]
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(call["clamp_value"]).sqrt(), dot))
        out = h + gate.unsqueeze(-1) * value.unsqueeze(-2)
        if call.get("image_tokens"):
            out = torch.where((call["input_ids"] == call["image_token_id"])[:, None, None], h, out)
        return {"out": _bf(out)}


# ---------------------------------------------------------------- the DSpark draft's Markov block

_WORD = 0xFFFFFFFF
# Philox4x32-10: the multipliers of counter words 0 and 2, and the key's increments a round
_PHILOX_MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
_PHILOX_KEY_STEPS = (0x9E3779B9, 0xBB67AE85)
_NO_ID = 2**62


def _wide_product(a, m):
    """(high, low) 32-bit words of a * m, a holding 32-bit words in int64: m in two 16-bit halves, so that no
    partial product leaves int64."""
    low_half, high_half = a * (m & 0xFFFF), a * (m >> 16)
    return (high_half + (low_half >> 16)) >> 16, (((high_half & 0xFFFF) << 16) + low_half) & _WORD


def _philox(key, c0, c1, c2, c3):
    """Philox4x32-10's four words of the counter (c0, c1, c2, c3) under the 64-bit key."""
    k0, k1 = key & _WORD, (key >> 32) & _WORD
    for _ in range(10):
        high0, low0 = _wide_product(c0, _PHILOX_MULTIPLIERS[0])
        high2, low2 = _wide_product(c2, _PHILOX_MULTIPLIERS[1])
        c0, c1, c2, c3 = high2 ^ c1 ^ k0, low2, high0 ^ c3 ^ k1, low0
        k0, k1 = (k0 + _PHILOX_KEY_STEPS[0]) & _WORD, (k1 + _PHILOX_KEY_STEPS[1]) & _WORD
    return c0, c1, c2, c3


def _markov_keys(call, values, step, start):
    """Each column's key at ``step``: its step logit (``values``, [sequences, columns]) where the sequence's
    temperature t is 0, else logit / t - log(-log1p(-u)), u = (w + 0.5) / 2^32 in f32 of the Philox word w of the
    column's global id g, ``start`` on (key noise_key, counter (g // 4, the sequence, step, noise_offset mod 2^32),
    word g mod 4)."""
    n, width = values.shape
    device = values.device
    ids = start + torch.arange(width, device=device)
    sequences = torch.arange(n, device=device)[:, None]
    words = _philox(call["noise_key"], (ids >> 2)[None], sequences, step, call["noise_offset"] & _WORD)
    words = torch.stack(torch.broadcast_tensors(*words))
    bits = words.gather(0, (ids & 3).expand(1, n, width))[0]
    uniform = (bits.float() + 0.5) * 2.0**-32
    t = call["temperatures"].float()[:, None]
    sampled = values / torch.where(t != 0, t, 1.0) - torch.log(-torch.log1p(-uniform))
    return torch.where(t != 0, sampled, values), ids


def _pick(keys, ids):
    """Each row's id: the lowest of its NaN keys' if it has one, else of its largest keys'."""
    nan = keys.isnan()
    top = keys.masked_fill(nan, -torch.inf).amax(1, keepdim=True)
    wins = torch.where(nan.any(1, keepdim=True), nan, keys == top)
    return ids.expand_as(keys).masked_fill(~wins, _NO_ID).amin(1)


class MarkovBlockReference(DistOpReference):
    def reference(self, calls, rank):
        """tokens, step_logits and noise_offset: SGLang's draft_markov_block with the sharded accept, every
        rank's columns in turn. A step's bias is each rank's markov_w2 rows times markov_w1's row of the token
        before, in f32, rounded to bf16 (SGLang's bf16 GEMV); its step logits the base logits plus it, in f32;
        its token the pick over every rank's keys (``_pick``; rank r's columns global ids r * shard on), the token
        before of the next step."""
        own = calls[rank]
        n, gamma, width = own["base_logits"].shape
        device = own["base_logits"].device
        prev = [call["draft_block_ids"][:, 0] for call in calls]
        tokens = torch.empty(n, gamma, dtype=torch.int64, device=device)
        step_logits = torch.empty(n, gamma, width, dtype=torch.float32, device=device)
        for step in range(gamma):
            keys, ids = [], []
            for r, call in enumerate(calls):
                latent = call["markov_w1"][prev[r]].float()
                bias = _bf(latent @ call["markov_w2"].float().T)
                values = call["base_logits"][:, step].float() + bias
                if r == rank:
                    step_logits[:, step] = values
                key, id_ = _markov_keys(call, values, step, r * width)
                keys.append(key)
                ids.append(id_)
            tokens[:, step] = _pick(torch.cat(keys, 1), torch.cat(ids))
            prev = [tokens[:, step]] * len(calls)
        return {"tokens": tokens, "step_logits": step_logits, "noise_offset": own["noise_offset"] + 1}


# ---------------------------------------------------------------- a DSpark verify step's head; the Engram layers' wkv
ENGRAM_LAYERS = 2  # the checkpoint's engram_layer_ids
ENGRAM_NGRAM = 4  # max_ngram_size: a token and its 3 predecessors
ENGRAM_HEADS = 8
ENGRAM_DIM = 256  # a hash column's table row
ENGRAM_COLS = (ENGRAM_NGRAM - 1) * ENGRAM_HEADS  # a token's hash columns a layer
ENGRAM_K = ENGRAM_COLS * ENGRAM_DIM  # wkv's input: a token's rows, flat
ENGRAM_N = (HC + 1) * HIDDEN  # wkv's output: a key per stream, then the value
ENGRAM_BLOCK = 32  # a table row's values an E8M0 scale (FP8_BLOCK_SIZE)


def _verify_hash_ids(call):
    """SGLang's MODE_VERIFY Engram hash ids [T, layers, (n - 1) * heads] (EngramHasher._torch_hash_ids, then
    compute_engram_hash_ids): row t is request t // rows_per_request's row t % rows_per_request, its predecessor at
    shift s the request's row s back where there is one, else its history row's (req_slots), oldest first; a shift
    past the row's position blocked, with image_tokens an id at or past mm_pad_shift the image token, and from an
    image token on every older shift blocked too; a blocked shift's id pad_id, else token_map's; then the rolling
    XOR of the ids times the layer's multipliers, bucketed by each n-gram size's primes, plus the offsets."""
    ids = call["input_ids"].long()
    hist = call["history"].long()
    n = hist.shape[1] + 1
    t = torch.arange(ids.shape[0], device=ids.device)
    shifts = torch.arange(n, device=ids.device)
    row = t // call["rows_per_request"]
    offset = t - row * call["rows_per_request"]
    in_batch = ids[(t[:, None] - shifts).clamp_min(0)]
    hist_col = (n - 2 - (shifts[None] - offset[:, None] - 1)).clamp(0, n - 2)
    from_hist = hist[call["req_slots"].long()[row]].gather(1, hist_col)
    tokens = torch.where(shifts[None] <= offset[:, None], in_batch, from_hist)
    blocked = call["positions"].long()[:, None] < shifts
    if call["image_tokens"]:
        tokens = tokens.masked_fill(tokens >= call["mm_pad_shift"], call["image_token_id"])
        blocked = (blocked | (tokens == call["image_token_id"])).int().cummax(-1).values.bool()
    mapped = call["token_map"].long()[torch.where(blocked, 0, tokens)]
    products = torch.where(blocked, call["pad_id"], mapped)[:, None] * call["multipliers"].long()
    rolling, hashes = products[..., 0], []
    for i in range(1, n):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling[..., None] % call["primes"].long()[:, i - 1])
    return torch.cat(hashes, -1) + call["offsets"].long()


class VerifyHeadReference(OpReference):
    def reference(self, **call):
        """streams: each token's embedding row in each stream; rows: each hash layer's table row of each of the
        token's hash columns where this rank's rows of the table hold it, its E4M3 values times their 32-block's
        E8M0 scale (2^(code - 127)), else zeros."""
        emb = call["embedding"][call["input_ids"].long()]
        hashes = _verify_hash_ids(call)
        rows = []
        for k in range(ENGRAM_LAYERS):
            table, codes = call[f"table{k}"], call[f"table{k}_scale"]
            local = hashes[:, k] - call[f"row_start{k}"]
            owned = (local >= 0) & (local < table.shape[0])
            local = torch.where(owned, local, 0)
            values = table.view(torch.uint8)[local].view(torch.float8_e4m3fn).float()
            scale = _pow2(codes[local]).repeat_interleave(ENGRAM_BLOCK, -1)
            rows.append(torch.where(owned[..., None], values * scale, 0.0))
        return {
            "streams": emb[:, None].expand(-1, HC, -1).contiguous(),
            "rows": _bf(torch.stack(rows)),
        }


class EngramKvReference(DistOpReference):
    def reference(self, calls, rank):
        """out: each Engram layer's rows times every rank's rows of the layer's wkv in f32, each E4M3 weight times
        its 32 x 32 block's E8M0 scale, rank r's n columns from r * n, rounded to bf16."""
        x = calls[rank]["x"].float()
        layers = x.shape[0]
        cols = [
            torch.bmm(x, _mx_weight(c["w"], c["w_scale"]).unflatten(0, (layers, -1)).transpose(1, 2))
            for c in calls
        ]
        return {"out": _bf(torch.cat(cols, -1))}


# ---------------------------------------------------------------- a DSpark verify step's end
class TargetTailReference(DistOpReference):
    """post_combine's streams and combine, normed; the target's argmax and the accept follow from the op's own
    ``hidden``: its check makes them (``_accepted``), so an index is compared with the one of the same logits."""

    def reference(self, calls, rank):
        """residual_out and hidden; and what ``check`` needs of the calls: ``step``, this rank's, and ``heads``, every
        rank's LM head and padding."""
        call = calls[rank]
        streams = _settled(call)
        combined = _combined(streams, call["pre"]).float()
        rms = torch.rsqrt(combined.square().mean(-1, keepdim=True) + call["norm_eps"])
        # what the op writes in place is read before it runs
        step = {k: v.clone() if isinstance(v, torch.Tensor) and k in _ACCEPT else v for k, v in call.items()}
        out = {
            "residual_out": streams,
            "hidden": _bf(combined * rms * call["norm_weight"].float()),
            "step": step,
            "heads": [(c["lm_head_weight"], c.get("pad", 0) if c is calls[-1] else 0) for c in calls],
        }
        # the tensors the step's accept writes: check's, off the op's hidden
        return {**out, **_accepted(out["hidden"], out)}

    def check(self, outputs, expected, schema):
        return super().check(outputs, {**expected, **_accepted(outputs["hidden"], expected)}, schema)


# the accept's inputs
_ACCEPT = (
    "candidates", "seq_lens", "verify_lens", "gate", "req_pool_indices", "history", "relay_seq_lens", "relay_tokens",
    "simulated_correct_len",
)  # fmt: skip


def _accepted(hidden, expected):
    """target_predict, every rank's logits (torch.matmul's in bf16, as SGLang's LM head) in torch.argmax's order: a
    NaN first, then the greater, then the lower index; and dspark_verify_tail's outputs of it."""
    from aklr.plugins.sglang.speculative.dspark.reference import VerifyTailReference

    keys, start, ids = [], 0, []
    for weight, pad in expected["heads"]:
        valid = weight.shape[0] - pad
        keys.append(torch.matmul(hidden.to(weight.dtype), weight.to(hidden.device).T)[:, :valid].float())
        ids.append(torch.arange(start, start + valid, device=hidden.device))
        start += weight.shape[0]
    step = expected["step"]
    target = _pick(torch.cat(keys, 1), torch.cat(ids)).view_as(step["candidates"])
    accept = {k: step.get(k) for k in _ACCEPT}
    return {"target_predict": target, **VerifyTailReference().reference(target_predict=target, **accept)}


# ---------------------------------------------------------------- the same with the draft's KV
class TargetEndReference(TargetTailReference):
    """deepseek_v41_flash_target_tail's, then deepseek_v41_draft_inject's reference on the rows its accept commits: the
    check makes both off the op's own ``hidden``, and compares the pools by their decoded records."""

    def reference(self, calls, rank):
        """The tail's tensors, the stages' pools and slots; and what ``check`` needs: ``inject``, the inject's call but
        for the committed lengths, its pools as they were before the op."""
        from aklr.plugins.sglang.models.deepseek_v41.reference import DraftInjectReference, draft_kv

        call = {**calls[rank], "hidden": calls[rank]["captured"], "eps": calls[rank]["kv_eps"]}
        pools = {k: v.clone() for k, v in call.items() if k.startswith("swa_cache_")}
        out = super().reference(calls, rank)
        out["inject"] = {**call, **pools, **draft_kv(call)}
        committed = {"commit_lens": out["gated_commit_lens"]}
        return {**out, **DraftInjectReference().reference(**{**out["inject"], **committed})}

    def check(self, outputs, expected, schema):
        from aklr.plugins.sglang.models.deepseek_v41.reference import DraftInjectReference

        expected = {**expected, **_accepted(outputs["hidden"], expected)}
        committed = {"commit_lens": expected["gated_commit_lens"]}
        expected |= DraftInjectReference().reference(**{**expected["inject"], **committed})
        return DraftInjectReference().check(outputs, expected, schema)


# ---------------------------------------------------------------- a DSpark draft step's end
class DraftTailReference(DistOpReference):
    """post_combine's streams and combine, normed; the block's tokens follow from the op's own ``hidden``: its check
    makes them (``_drafted``), so a token is compared with the one of the same logits."""

    def reference(self, calls, rank):
        """residual_out, combined and hidden; and what ``check`` needs of the calls: ``ranks``, each rank's
        arguments of the Markov block."""
        call = calls[rank]
        streams = _settled(call)
        combined = _combined(streams, call["pre"])
        rms = torch.rsqrt(combined.float().square().mean(-1, keepdim=True) + call["norm_eps"])
        # the op advances the noise in place: it is read before it runs
        ranks = [{k: c[k] for k in _DRAFTED} | {"noise_offset": c["noise_offset"].clone()} for c in calls]
        out = {
            "residual_out": streams,
            "combined": combined,
            "hidden": _bf(combined.float() * rms * call["norm_weight"].float()),
            "ranks": ranks,
            "rank": rank,
        }
        return {**out, **_drafted(out["hidden"], out)}

    def check(self, outputs, expected, schema):
        drafted = _drafted(outputs["hidden"], expected)
        # a greedy sequence's step logits are nobody's: the op may leave them unwritten
        greedy = expected["ranks"][expected["rank"]]["temperatures"] == 0
        drafted["step_logits"] = torch.where(
            greedy[:, None, None], outputs["step_logits"], drafted["step_logits"]
        )
        return super().check(outputs, {**expected, **drafted}, schema)


# the Markov block's arguments beside the base logits
_DRAFTED = ("lm_head_weight", "markov_w1", "markov_w2", "draft_block_ids", "temperatures", "noise_key")


def _drafted(hidden, expected):
    """tokens, step_logits and noise_offset: deepseek_v41_flash_markov_block's on every rank's base logits,
    torch.matmul's in bf16 of ``hidden``, as SGLang's LM head; block_ids: the anchors, then the tokens."""
    ranks = []
    for call in expected["ranks"]:
        weight = call["lm_head_weight"].to(hidden.device)
        n = call["draft_block_ids"].shape[0]
        logits = torch.matmul(hidden.to(weight.dtype), weight.T)
        ranks.append({**call, "base_logits": logits.view(n, -1, logits.shape[-1])})
    out = MarkovBlockReference().reference(ranks, expected["rank"])
    anchors = ranks[expected["rank"]]["draft_block_ids"][:, :1]
    return {**out, "block_ids": torch.cat([anchors, out["tokens"]], 1)}


# ---------------------------------------------------------------- a DSpark verify step's start
class VerifyStartReference(DistOpReference):
    def reference(self, calls, rank):
        """deepseek_v41_verify_metadata's tensors, row_values' padding zeros, the head's streams, and the Engram
        layers' projection of the rows put together from every rank's own hash columns."""
        from aklr.plugins.sglang.models.deepseek_v41.reference import VerifyMetadataReference

        own = calls[rank]
        out = VerifyMetadataReference().reference(**own)
        pad = own["row_values"].shape[1] - own["input_ids"].shape[0]
        out["row_values"] = torch.nn.functional.pad(out["row_values"], (0, pad))
        mine = ENGRAM_COLS // len(calls)
        parts = []
        for r, call in enumerate(calls):
            head = VerifyHeadReference().reference(**{**call, "req_slots": call["req_pool_indices"]})
            parts.append(head["rows"][:, :, r * mine : (r + 1) * mine])
            if r == rank:
                out["streams"] = head["streams"]
        x = torch.cat(parts, 2).flatten(2)
        return {**out, **EngramKvReference().reference([{**call, "x": x} for call in calls], rank)}
