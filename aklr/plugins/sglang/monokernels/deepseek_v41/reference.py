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

import torch

from aklr.core.contract.reference import DistOpReference, OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference

__all__ = [
    "BLOCK_ROWS",
    "CANDIDATE_BLOCKS",
    "DRAFT_STAGES",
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
    "IndexAttnFfnReference",
    "IndexAttnFrontReference",
    "IndexLogitsReference",
    "IndexMapCompactReference",
    "IndexQueryAttnFrontReference",
    "IndexReindexLogitsReference",
    "IndexReindexTableReference",
    "IndexWalkPlanReference",
    "DraftInjectReference",
    "PostCombineNormReference",
    "PostCombineReference",
    "PostGateReference",
    "walk_plan",
]

HIDDEN = 5120
HC = 4  # the residual's streams
Q_RANK = 1280
TOPK = 512  # an index source's top-k compressed rows
WINDOW = 128
KEYS = TOPK + WINDOW  # a row's attention keys at most
RECORD = 584  # a V4 record's bytes: 576 of data, then 8 of scales
DRAFT_STAGES = 3  # DeepSeek-V4.1-Flash's DSpark draft's (dspark_target_layer_ids)
INDEX_HEADS = 32
INDEX_DIM = 128
CANDIDATE_BLOCKS = 2048  # a candidate source's top blocks
BLOCK_ROWS = 8  # a candidate block's rows, and an index tile's keys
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
def _seam(call, x, fold):
    """(streams, post, comb, pre, normed) of a seam on call's rows: with fold, stream k of the
    residual takes ((post_k x + comb_0k r_0) + comb_1k r_1) + comb_2k r_2 + comb_3k r_3, to bf16;
    the mixes, hc_fn times the streams over their RMS, make this sublayer's pre, post and comb; the
    layer input is the streams weighted by the call's pre, to bf16, through RMSNorm to bf16."""
    streams = call["residual"].float()
    if fold:
        post, comb = call["post"].float(), call["comb"].float()
        mixed = post[..., None] * x.float()[:, None] + comb[:, 0, :, None] * streams[:, :1]
        for j in range(1, HC):
            mixed = mixed + comb[:, j, :, None] * streams[:, j : j + 1]
        streams = _bf(mixed)
    pre_in = call["pre"].float()
    layer_input = pre_in[:, 0, None] * streams[:, 0]
    for h in range(1, HC):
        layer_input = layer_input + pre_in[:, h, None] * streams[:, h]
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
    return streams, post, comb, pre, normed


def _owners(call, tp):
    """[(rank, its rows)] of the rows each rank's seam takes in a step: token parallel, every rank
    its own share; else the calling rank all of them (rank None)."""
    m = call["positions"].shape[0]
    if not call.get("token_parallel", False):
        return [(None, slice(0, m))]
    n = m // tp
    return [(q, slice(q * n, (q + 1) * n)) for q in range(tp)]


def _front(calls, rank):
    """K1's front on rank: (outputs, normed, qr, q_lat, streams), normed, qr and the MXFP8 q latent
    of every row, each row's from the rank whose seam takes it."""
    call = calls[rank]
    m, device = call["positions"].shape[0], call["residual"].device
    normed = torch.empty(m, HIDDEN, device=device)
    qr = torch.empty(m, Q_RANK, device=device)
    kv = torch.empty(m, 512, device=device)
    for q, rows in _owners(call, len(calls)):
        c = call if q is None else calls[q]
        seam = _seam(c, c["x"], c["fold"])
        if q is None or q == rank:
            own = seam
        normed[rows] = seam[4]
        qkv = _mxfp8(seam[4]) @ _mx_weight(c["wqkv"], c["wqkv_scale"]).T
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
    streams, post, comb, pre, _ = own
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


def _front_failures(outputs, expected, pools, fp4):
    """The failures of K1's own checks: its pools (``_pool_failure``) and its FP4 index query."""
    failures = {}
    for name, slots in pools:
        compressed = name == "comp_cache"
        unchecked = expected["collided_comp_slots"] if compressed else None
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
        out, _, _, _, streams = _front(calls, rank)
        table, lens = _key_table(
            call["slots"], call["window_slots"], call["window_lens"], call["topk_slots"], call["topk_lens"]
        )
        captures = call["captures"].clone()
        if call["capture"] >= 0:
            mean = (((streams[:, 0] + streams[:, 1]) + streams[:, 2]) + streams[:, 3]) * 0.25
            captures[:, call["capture"] * HIDDEN : (call["capture"] + 1) * HIDDEN] = mean.to(captures.dtype)
        return out | {"key_table": table, "key_lens": lens, "captures": captures}


class IndexAttnFrontReference(_FrontReference):
    def reference(self, calls, rank):
        """K1's outputs on rank, and every row's normed input and qr."""
        out, normed, qr, _, _ = _front(calls, rank)
        return out | {"normed": normed.bfloat16(), "qr": qr.bfloat16()}


class IndexQueryAttnFrontReference(_FrontReference):
    fp4 = True

    def reference(self, calls, rank):
        """deepseek_v41_index_attn_front's, and every row's index query and head weights."""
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
    written index slots), as flash_c2_decode_kernel and flash_index_k_split_kernel leave them."""
    ring, cache = call["kv_ring"].clone(), call["comp_cache"].clone()
    index_k, index_k_scale = call["index_k"].clone(), call["index_k_scale"].clone()
    proj = normed @ call["comp_weight"].float().T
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
        cos, sin = freqs[pos - 1, 0::2], freqs[pos - 1, 1::2]
        even, odd = latent[NOPE::2], latent[NOPE + 1 :: 2]
        turned = torch.stack((_bf(even * cos - odd * sin), _bf(even * sin + odd * cos)), dim=-1).flatten()
        values = torch.cat((latent[:NOPE], turned)).unflatten(-1, (-1, 16))
        # fake_quant_compressed_kv: a 16-group on the E2M1 grid at its E4M3 scale
        scale = (values.abs().amax(-1, keepdim=True) * (1.0 / 6)).clamp(2.0**-9, 448.0)
        scale = scale.to(torch.float8_e4m3fn).float()
        values = (_fp4_grid((values / scale).clamp(-6, 6)) * scale).flatten()
        slot = torch.tensor([loc >> 1], device=device)
        _write_records(cache, slot, values[None])
        written.append(loc >> 1)
        if at > 0:
            k = _bf(latent @ call["wk"].float().T)
            k = _bf(_rms_norm(k, call["k_norm_weight"], call["k_norm_eps"]))
            cos, sin = freqs[pos & ~1, 0::2], freqs[pos & ~1, 1::2]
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
        """deepseek_v41_index_query_attn_front's, and the compressor's writes."""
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
    back, to bf16; each group's eight heads through wo_a to bf16, in MXFP8 through wo_b to bf16."""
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
    groups = heads_out.flatten(1).unflatten(-1, (-1, 8 * 512))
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


def _moe(call, x):
    """(This rank's MoE output on x before the group's sum, its rows of unsure routes): router
    logits in f32, sqrt(softplus) scores, the topk experts by score plus correction_bias (aiter's
    order), their weights the renormalized scores times 1.5; each pick's output times its weight to
    bf16, added in pick order to bf16; plus the shared expert (vLLM's MXFP8, gate and up to bf16,
    min(gate, 10) to bf16, silu to bf16, times clamp(up, -10, 10) to bf16, down to bf16), to bf16."""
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
    return _bf(out + shared), _ambiguous(call, logits)


def _ambiguous(call, logits):
    """Each row whose topk-th and next expert's biased scores are within _ROUTE_WIDTH of its top
    score: its input a bf16 step off (the attention's p in bf16) may route it either way."""
    scores = torch.where(logits > 20, logits, torch.nn.functional.softplus(logits)).sqrt()
    biased = (scores + call["correction_bias"].float()).topk(call["topk"] + 1, dim=-1).values
    return biased[:, -2] - biased[:, -1] <= _ROUTE_WIDTH * biased[:, 0].abs()


def _attn_ffn(calls, rank, tables):
    """K2 on rank: the group's attention outputs summed in rank order to bf16, folded into each
    seam's streams; the group's MoE outputs on the seams' normed inputs summed in rank order."""
    call = calls[rank]
    device = call["residual"].device
    attention = _bf(sum(_attention(c, *tables[q]).to(device) for q, c in enumerate(calls)))
    owners = _owners(call, len(calls))
    if owners[0][0] is None:
        # every rank's seam takes every row: each rank's MoE on its own seam's input
        seams = [_seam(c, attention, True) for c in calls]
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
    out = _bf(sum(o.to(device) for o, _ in moes))[mine]
    ambiguous = torch.stack([a.to(device) for _, a in moes]).any(0)[mine]
    streams, post, comb, pre, _ = own
    return {
        "ambiguous_rows": ambiguous,
        "out": out.bfloat16(),
        "residual_out": streams.bfloat16(),
        "post_out": post,
        "comb_out": comb,
        "pre_out": pre,
    }


class _FfnReference(DistOpReference):
    """K2's check: out on the rows whose routes are sure (``_ambiguous``), the rest by the bounds."""

    def check(self, outputs, expected, schema):
        sure = ~expected["ambiguous_rows"][:, None]
        out = torch.where(sure, outputs["out"], expected["out"])
        return super().check({**outputs, "out": out}, expected, schema)


class AttnFfnReference(_FfnReference):
    def reference(self, calls, rank):
        """K2's outputs on rank, each rank's attention on its key table."""
        return _attn_ffn(calls, rank, [(c["key_table"], c["key_lens"]) for c in calls])


class IndexAttnFfnReference(_FfnReference):
    def reference(self, calls, rank):
        """K2's outputs on rank, each rank's attention on the key table its rows' slots, windows and
        top-k rows make (deepseek_v41_attn_front's)."""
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
        row = torch.arange(page_table.shape[0], device=page_table.device)
        owners = row - row % call["rows_per_request"]
        p = torch.arange(page_table.shape[1] * PLANE_PAGE, device=page_table.device)
        slots = page_table.long()[owners[:, None], p // PLANE_PAGE] * PLANE_PAGE + p % PLANE_PAGE
        valid = (p < seq_lens[:, None]) & (seq_lens[:, None] > TOPK)
        return {"logits": _logits(call, slots, valid), "valid": valid}


class IndexReindexLogitsReference(_LogitsReference):
    def reference(self, **call):
        """logits: each row's score of column j * 8 + i, key i of index tile block_table[row, j], for
        columns below block_lens where those are more than TOPK (valid)."""
        table, lens = call["block_table"], call["block_lens"]
        c = torch.arange(table.shape[1] * BLOCK_ROWS, device=table.device)
        slots = table.long()[:, c // BLOCK_ROWS] * BLOCK_ROWS + c % BLOCK_ROWS
        valid = (c < lens[:, None]) & (lens[:, None] > TOPK)
        return {"logits": _logits(call, slots, valid), "valid": valid}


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


class IndexReindexTableReference(OpReference):
    def reference(self, **call):
        """Each row's candidate blocks (unordered, its kept ones first) with the newest, (seq_lens -
        1) // 8, moved to the last kept place where it is kept (block_ids_out); each block's index
        tile in its request's first row's page table (block_table, 0 for -1); and the columns the
        row sees, its kept blocks' rows but the last's past seq_lens (block_lens)."""
        ids, page_table, seq_lens = (
            call["block_ids"].long(),
            call["page_table"].long(),
            call["seq_lens"].long(),
        )
        rows, width = ids.shape
        live = ids >= 0
        kept = live.sum(-1)
        newest = (seq_lens - 1) // BLOCK_ROWS
        place = torch.arange(width, device=ids.device)
        at = torch.where(live & (ids == newest[:, None]), place, -1).amax(-1)
        last = kept - 1
        moved = torch.where(place == last[:, None], ids, 0).sum(-1)
        swap = (at >= 0)[:, None]
        out = torch.where(swap & (place == at[:, None]), moved[:, None], ids)
        out = torch.where(swap & (place == last[:, None]), newest[:, None], out)
        row = torch.arange(rows, device=ids.device)
        owners = row - row % call["rows_per_request"]
        units = PLANE_PAGE // BLOCK_ROWS
        # the tiles of the places kept before the move
        pages = page_table[owners[:, None], torch.where(live, out // units, 0)]
        table = torch.where(live, pages * units + out % units, 0)
        tail = torch.where(place == last[:, None], out, 0).sum(-1)
        span = (seq_lens - tail * BLOCK_ROWS).clamp(0, BLOCK_ROWS)
        lens = torch.where(kept > 0, (kept - 1) * BLOCK_ROWS + span, 0)
        return {"block_ids_out": out.int(), "block_table": table.int(), "block_lens": lens.int()}


class IndexMapCompactReference(OpReference):
    def reference(self, **call):
        """raw_out: column c's position block_ids[row, c // 8] * 8 + c % 8; page_out: its slot in the
        row's page table; -1 stays -1."""
        cols, ids, page_table = (
            call["compact_cols"].long(),
            call["block_ids"].long(),
            call["page_table"].long(),
        )
        valid = cols >= 0
        col = cols.clamp(min=0)
        pos = ids.gather(1, col // BLOCK_ROWS) * BLOCK_ROWS + col % BLOCK_ROWS
        page = page_table.gather(1, torch.where(valid, pos // PLANE_PAGE, 0))
        return {
            "raw_out": torch.where(valid, pos, -1).int(),
            "page_out": torch.where(valid, page * PLANE_PAGE + pos % PLANE_PAGE, -1).int(),
        }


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


class PostCombineNormReference(OpReference):
    def reference(self, **call):
        """``PostCombineReference``'s, and normed: the RMSNorm of combined (as rounded)."""
        streams = _settled(call)
        y = _combined(streams, call["pre"])
        yf = y.float()
        normed = (
            yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + call["eps"]) * call["norm_weight"].float()
        )
        return {"residual_out": streams, "combined": y, "normed": _bf(normed)}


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


# ---------------------------------------------------------------- a verify's committed KV into the draft stages
class DraftInjectReference(OpReference):
    """Its check: each stage's pool by its decoded records (``_pool_failure``)."""

    def reference(self, **call):
        """Each stage's pool with its committed rows' records, and the slots they wrote (written_slots)."""
        kv, per = call["kv"], call["rows_per_request"]
        rows = torch.arange(kv.shape[0], device=kv.device)
        pos, freqs = call["positions"].long(), call["freqs"].float()
        live = (rows % per < call["commit_lens"].long()[rows // per]) & (pos >= 0) & (pos < freqs.shape[0])
        slots = torch.where(live, call["full_to_swa"][call["cache_loc"]], -1)
        pair = freqs[pos.clamp(0, freqs.shape[0] - 1)]
        out = {"written_slots": slots, "swa_slots": slots.int()}
        for s in range(DRAFT_STAGES):
            v = _rms_norm(kv[:, s].float(), call["kv_norm_weight"][s], call["eps"])
            v = torch.cat((v[:, :NOPE], _rope(v[:, NOPE:], pair[:, 0::2], pair[:, 1::2])), dim=-1)
            cache = call[f"swa_cache_{s}"].clone()
            _write_records(cache, slots, v)
            out[f"swa_cache_{s}"] = cache
        return out

    def check(self, outputs, expected, schema):
        pools = [f"swa_cache_{s}" for s in range(DRAFT_STAGES)]
        failures = super().check({**outputs, **{k: expected[k] for k in pools}}, expected, schema)
        for name in pools:
            if why := _pool_failure(outputs[name], expected[name], expected["written_slots"]):
                failures[name] = why
        return failures
