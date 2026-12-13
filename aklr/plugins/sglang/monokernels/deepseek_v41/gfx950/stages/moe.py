# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""Run routing, the shared and routed experts, and the TP reduction of one V4.1 layer."""

import os as _os  # TMP-BW

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from aklr.plugins.sglang.monokernels.common.mx import (
    FP4,
    FP8,
    FP8_MAX,
    UNIT_SCALE,
    clamp_fp8,
    code_ceil,
    fp4_tile_load,
    mfma_scaled,
    rcp_pow2,
    scale_index,
)
from aklr.plugins.sglang.monokernels.common.ops import (
    CM_DEV,
    CM_NT,
    KEY_LEAST,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    dpp_i32,
    f32_key,
    fp8_pack4,
    fresh,
    hw_exp2,
    hw_rcp,
    lane_gather,
    lanes_below,
    popcount,
    read_lane_i32,
    row_sum,
    rsrc,
    sum_partials,
    uniform,
    wave_max_i32,
    wave_sort_ascending,
)
from aklr.plugins.sglang.monokernels.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    pair_layout,
)
from aklr.plugins.sglang.monokernels.common.stamps import stamp, stamp_val, stamp_w01, stamp_wave  # TMP-TL
from aklr.plugins.sglang.monokernels.common.sync import (
    preg,
    publish,
    dreg,
    put_sent,
    sent_word,
    sreg,
    sum_sent,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages import moe_plan as mplan
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.dims import UG_PART

# FlyDSL keys a build by the source of same-directory functions it names: import helpers by name
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.gemv import (
    ROWS,
    TILE,
    gemv_fp8_loads,
    gemv_fp8_mfmas,
    ld_f32,
    lds_row,
    lds_tail,
    plus,
    poll_copy,
    tile_rows,
    token_tiles,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.moe_shape import (
    MASK_WORDS,
    MoeBuild,
    route_shape,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.router import PARTS as ROUTER_PARTS
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.router import (
    _k0s,
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.seam import (
    HIDDEN,
    lin_rstd,
    lssq_specs,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.token_par import peer_offsets

# a pick tile is a token tile's MFMA N: ``gather_x8r`` fills one from the other
assert mplan.TILE == TILE
SCALE = 1.5
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DOWN_TASKS = HIDDEN // ROWS
# (task, slot) scale blocks a down wave holds a round: at 4 the wave spills
DOWN_R_MAX = 2
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
# a reduce task's columns: 32 keeps each thread's poll to 1-2 passes
RED_COLS = 32
RED_TASKS = HIDDEN // RED_COLS
# CTA b polls route copy b % ROUTE_COPIES, so CTAs do not serialize on one region
ROUTE_COPIES = 8
X8_WORDS = HIDDEN // 4
TAGS = 256  # the ug queue's / down count's slots, a word each: ``c["tag"]`` picks one

XQ0 = 0
DOWN0 = 0
RED0 = 0


# the MoE stages' kernel arguments, in launch order
ARGS = (
    "x",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
)


def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
    rs = route_shape(key)
    tokens, experts, topk = key.tokens, rs.experts, rs.topk
    d = rs.dims
    pairs = {
        # the routed experts' and the shared expert's MXFP8 x: their amax floors differ
        "x8r": tokens * X8_WORDS // 2,
        "x8rs": tokens * HIDDEN // 32 // 2,
        "x8": tokens * X8_WORDS // 2,
        "x8s": tokens * HIDDEN // 32 // 2,
        # a token's four MXFP8 regions written (plain words): ``stage_xq``
        "x8rdy": X8C * tokens,  # TMP-X8C
        "logit": tokens * experts * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * topk,
        "smid": tokens * d.sh_inter,
        # SMID quantize_fp8'd (``smid_quant``): the down stage's MXFP8 rows
        "smq": tokens * d.sh_inter // 4,
        "smc": tokens * d.sh_inter // 32,
        # a pick a row, in the slot order (``RouteShape.order0``)
        "mid": rs.picks * d.mid_words,
        "mids": rs.picks * d.inter // 32,
        # an ug task's done flag (``stage_ug``)
        "ugf": (rs.max_tiles if rs.multi else rs.max_u) * rs.ug_parts,
        # the ug task queue: tagged words, counting up from the step's clear
        "ugq": TAGS // 2,
        # the down stage's arrival count, a word a tag (``take_down_rank``); one token
        # tile: the down unit queue (``take_down_unit``)
        "dq": TAGS // 2,
    }
    if not rs.multi:
        # down by queue units (``run_down_y``): each pick's bf16 contribution
        # [pick][HIDDEN] and the shared expert's rows [task][token][16], tagged pairs
        pairs["dy"] = rs.picks * HIDDEN // 2
        pairs["sdo"] = DOWN_TASKS * tokens * ROWS // 2
    return pair_layout(pairs.items())


def region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


# ---------------------------------------------------------------- xq
@flyc.jit
def stage_xq(c, t):
    """Quantize token t's x into X8R and X8, a group of 32 a thread."""
    tid = c["tid"]
    a = c["args"]
    # thread g < 160 owns the 32 values of group g; the rest mirror thread 159
    g = fx.min(tid, HIDDEN // 32 - 1)
    mine = tid < HIDDEN // 32
    # 32 bf16 as four 16-byte loads: a load an element leaves the stage issue bound
    words = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["x"]),
                (t * HIDDEN + g * 32) // 2 + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for q in range(4)
    ]
    v = [(bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2]) for i in range(32)]
    amax0 = abs(v[0])
    for y in v[1:]:
        amax0 = fx.max(amax0, abs(y))
    # routed experts: amax floored 1e-10; shared expert: vLLM's mxfp8_e4m3_quantize
    if mine:
        put_mxfp8_group(c, "x8r", "x8rs", t, g, v, fx.max(amax0, fx.Float32(1e-10)))
        put_mxfp8_group_vllm(c, "x8", "x8s", t, g, v, amax0)


def put_mxfp8_group(c, words_mb, codes_mb, t, g, v, amax):
    """Store token t's group g of 32 values as MXFP8 into ``words_mb`` / ``codes_mb``."""
    code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
    inv = rcp_pow2(code)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


FLT_MIN = 1.1754943508222875e-38


def vllm_mx_code(amax):
    """vLLM's ``mxfp8_e4m3_quantize`` scale code: ceil power of two of RN(max(amax, FLT_MIN) / 448)."""
    a = fx.max(amax, fx.Float32(FLT_MIN))
    q = div_rn(a, fx.Float32(FP8_MAX), fx.Float32(1.0 / FP8_MAX))
    bits = q.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    return fx.min(fx.max(e, fx.Int32(0)), fx.Int32(254))


def put_mxfp8_group_vllm(c, words_mb, codes_mb, t, g, v, amax):
    """``put_mxfp8_group`` with vLLM's scale rule (``vllm_mx_code``)."""
    code = vllm_mx_code(amax)
    inv = ((254 - code) << 23).bitcast(fx.Float32)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


XQN = int(_os.environ.get("SGLANG_AMD_MONO_XQN", "1"))  # TMP-XQN
X8L = int(_os.environ.get("SGLANG_AMD_MONO_X8L", "1"))  # TMP-X8L
# TMP-X8C: X8RDY copies; CTA b polls copy b % X8C (every CTA polls X8RDY: one copy
# a hot line whose re-polls queue behind each other)
X8C = int(_os.environ.get("SGLANG_AMD_MONO_X8C", "1"))


@flyc.jit
def put_x8rdy(c, t, tid):
    """TMP-X8C: token t's X8RDY in every copy, a copy a thread (past a drain)."""
    if tid < X8C:
        c["put"](c["x8rdy"], tid * c["S"] + t, 1)


def _xq_words(ys, amax, vllm):
    """TMP-XQN: a lane's 8 values as two FP8 words under one of ``stage_xq``'s rules, and the code."""
    if vllm:
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
    else:
        code = code_ceil(fx.max(amax, fx.Float32(1e-10)) * fx.Float32(1.0 / FP8_MAX))
        inv = rcp_pow2(code)
    words = [fp8_pack4(*[clamp_fp8(ys[4 * h + i] * inv) for i in range(4)]) for h in range(2)]
    return fx.Vector.from_elements(words, fx.Int32), code


@flyc.jit
def xq_norm_put(c, t, col, ys, live):
    """TMP-XQN: the norm's 8 bf16 values ``ys`` of token t at columns col .. col + 8
    straight into X8R / X8 (``stage_xq``'s two rules), a group of 32 over 4 lanes."""
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    amax = butterfly(amax, (1, 2), fx.max)
    g = col // 32
    q = (col % 32) // 8
    wr, cr = _xq_words(ys, amax, False)
    wv, cv = _xq_words(ys, amax, True)
    if live:
        st_dev(wr, c["x8r"], t * X8_WORDS + g * 8 + 2 * q)
        st_dev(wv, c["x8"], t * X8_WORDS + g * 8 + 2 * q)
        if q == 0:
            st_dev(cr, c["x8rs"], t * (HIDDEN // 32) + g)
            st_dev(cv, c["x8s"], t * (HIDDEN // 32) + g)


# ---------------------------------------------------------------- router
ROUTER_K = HIDDEN // ROUTER_PARTS
ROUTER_UNITS = ROUTER_K // 4  # a router task's 4-column units a token (``router_x_normed``)


def router_weights(c, task):
    """The router task's gate rows, ``router_tiles`` 16-row tiles, loaded
    (``stage_router`` takes them early)."""
    rs = c["rs"]
    tiles = rs.router_tiles
    tile0 = task % rs.router_group_tasks // ROUTER_PARTS * tiles
    part = task % ROUTER_PARTS
    return [
        router_weight_loads(
            c["args"]["gate_w"], tile0 + i, part, c["lane"], c["wave"], CM_NT
        )
        for i in range(tiles)
    ]


def router_prefetch(gate_w, rs, bid, lane, wave):  # TMP-RPRE
    """``router_weights`` of CTA ``bid``'s router task, issued at the FFN's start (a CTA
    without one: out-of-range loads, no traffic). One task a CTA at most."""
    assert rs.router_tasks <= BLOCKS
    task = first_task(bid, rs.router0)
    live = task < rs.router_tasks
    task = live.select(task, fx.Int32(0))
    nbytes = live.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    tiles = rs.router_tiles
    tile0 = task % rs.router_group_tasks // ROUTER_PARTS * tiles
    part = task % ROUTER_PARTS
    return [
        router_weight_loads(gate_w, tile0 + i, part, lane, wave, CM_NT, nbytes)
        for i in range(tiles)
    ]


@flyc.jit
def stage_router(c, task, wvs):
    """Router task: K part ``part`` of ``router_tiles`` 16-row tiles of the gate times
    the group's tokens -> f32 sums."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    rs = c["rs"]
    experts = rs.experts
    groups, per = rs.router_groups
    per_group, tiles_a_task = rs.router_group_tasks, rs.router_tiles
    tile0 = task % per_group // ROUTER_PARTS * tiles_a_task
    part = task % ROUTER_PARTS
    g0 = 0 if groups == 1 else task // per_group * per
    # read before the dynamic branches: a method call on c inside one carries c
    dot_norm = c.get("dot_norm")
    # the group's token tiles: (first token, tokens), tokens traced past one group
    tiles = [
        (
            plus(g0, j0),
            min(TILE, s - j0)
            if groups == 1
            else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
        )
        for j0 in range(0, per, TILE)
    ]
    if const_expr(dot_norm is None):
        xs = [
            router_x_loads(a["x"], part, n, lane, wave, CM_DEV, t0) for t0, n in tiles
        ]
    else:
        xs = router_x_normed(c, dot_norm, part, g0, per)
    stamp(c, 75)  # TMP-TL
    for (t0, n), xvs in zip(tiles, xs):
        for i in range_constexpr(tiles_a_task):
            router_tile_mfma(wvs[i], xvs, lane, wave, red + i * WAVES * 256)
        gpu.barrier()
        # thread (row tile, token, row): a tile's 256 threads, TILE tokens
        i, q = tid // (ROWS * TILE), tid % (ROWS * TILE)
        r, tl = q % ROWS, q // ROWS
        if (tid < tiles_a_task * ROWS * TILE) & (tl < n):
            v = row_sum(red + i * WAVES * 256, r, tl)
            row = (tile0 + i) * ROWS + r
            c["put"](
                c["logit"], (plus(t0, tl) * experts + row) * ROUTER_PARTS + part, v
            )
        gpu.barrier()


def router_x_normed(c, dn, part, g0, per):
    """``stage_router``'s x operands (``router_x_loads``' layout) from the FFN seam's LIN
    (``dn``: its LIN and LSSQ regions and the norm weight), the task normalizing its
    own K part as the norm does (``seam.lin_rstd``, bf16((x rstd) w)): the router waits
    for the slices, not for the norm. Every LIN word of the part polled once (a thread
    4 columns a unit) and landed normalized in LDS (``rxl``, a token a row), wave w
    taking the rstd of the group's tokens w, w + 8, .. (LDS past the x tile) in the
    same poll; the MFMA operands then read from LDS."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    stamp_w01(c, 41, 42, 4)  # TMP-TL
    xl = c["rxl"]
    rs_lds = xl + per * lds_row(ROUTER_K // 2)
    units = per * ROUTER_UNITS
    rounds = -(-units // THREADS)
    if const_expr(RPX == 1):  # TMP-RPX
        us = [fx.min((tid + 256) % 512 + THREADS * i, units - 1) for i in range(rounds)]
    else:
        us = [fx.min(tid + THREADS * i, units - 1) for i in range(rounds)]
    cols = [part * ROUTER_K + u % ROUTER_UNITS * 4 for u in us]
    # the norm weights, which no wait decides: issued first
    gws = [
        fx.Vector(bo.buffer_load(rsrc(dn["w"]), col // 2, vec_width=2, dtype=T.i32))
        for col in cols
    ]
    stamp_w01(c, 43, 44, 4)  # TMP-TL
    waves_tokens = -(-per // WAVES)
    specs = []
    for k in range_constexpr(waves_tokens):
        tok = fx.min(plus(g0, _rpx_j(wave, k)), s - 1)  # TMP-RPX
        specs += lssq_specs(dn["lssq"], tok, lane)
    for u, col in zip(us, cols):
        tok = fx.min(plus(g0, u // ROUTER_UNITS), s - 1)
        # two pairs from an even one: 16-byte aligned, inside one run of a dual region
        specs.append((dn["lin"], (tok * HIDDEN + col) // 2, 2))
    got = c["poll"](specs, sleep=RPS) if const_expr(RPS) else c["poll"](specs)  # TMP-RPS
    stamp(c, 74)  # TMP-TL
    stamp_wave(c, 54, 62)  # TMP-TL
    per_tok = len(lssq_specs(dn["lssq"], 0, lane))
    for k in range_constexpr(waves_tokens):
        r = lin_rstd(lane, got[k * per_tok : (k + 1) * per_tok])
        j = _rpx_j(wave, k)  # TMP-RPX
        put_lds_live(rs_lds + j, r.bitcast(fx.Int32), (lane == 0) & (j < per))
    gpu.barrier()
    stamp(c, 78)  # TMP-TL
    e = waves_tokens * per_tok
    for i in range_constexpr(rounds):
        u = us[i]
        r = fx.Int32(fx.ptr_load(rs_lds + u // ROUTER_UNITS)).bitcast(fx.Float32)
        words = got[e + i]
        out = [
            bf16_pair(
                (bf_lo(words[q]) * r) * bf_lo(gws[i][q]),
                (bf_hi(words[q]) * r) * bf_hi(gws[i][q]),
            ).bitcast(fx.Int32)
            for q in range(2)
        ]
        at = u // ROUTER_UNITS * lds_row(ROUTER_K // 2) + u % ROUTER_UNITS * 2
        fx.ptr_store(fx.Vector.from_elements(out, fx.Int32), xl + at)
    gpu.barrier()
    stamp(c, 79)  # TMP-TL
    xs = []
    for j0 in range(0, per, TILE):
        n = min(TILE, per - j0)
        row = j0 + fx.min(lane % 16, n - 1)
        xs.append(
            [
                fx.ptr_load(
                    xl + (row * lds_row(ROUTER_K // 2) + (k0 - part * ROUTER_K) // 2),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for k0 in _k0s(part, lane, wave)
            ]
        )
    return xs


def _rpx_j(wave, k):  # TMP-RPX
    if RPX == 2:
        return (wave + 4) % WAVES
    return wave + WAVES * k


@flyc.jit
def put_lds_live(ptr, v, live):
    if live:
        fx.ptr_store(v, ptr)


# ---------------------------------------------------------------- route
def _score(x):
    """sqrt(log2(1 + exp2(x log2e)) ln2), x itself past 20 (topk_gating)."""
    sp = (x > fx.Float32(20.0)).select(
        x,
        fx.Float32(
            rocdl.log(
                T.f32, (fx.Float32(1.0) + hw_exp2(x * fx.Float32(LOG2E))).ir_value()
            )
        )
        * fx.Float32(LN2),
    )
    return fmath.sqrt(sp)


@flyc.jit
def route_scores(c, t):
    """Token t's scores, an expert a thread over every wave: its router parts polled
    and summed in part order (f32, vLLM's gate) -> score; the biased value's order
    key (``f32_key``, NaN as -inf) -> LDS ``red`` at the expert, the unbiased score
    (NaN as 0) ``experts`` past."""
    tid, red = c["tid"], c["red"]
    experts = c["rs"].experts
    assert experts <= THREADS and ROUTER_PARTS == 4
    ts = t - t % RDUP if const_expr(RDUP) else t  # TMP-RD
    if tid < experts:
        # the bias in flight before the logits' wait
        bias = ld_f32(c["args"]["bias"], tid)
        got = c["poll"](
            [(c["logit"], (ts * experts + tid) * ROUTER_PARTS + h, 2) for h in (0, 2)]
        )
        parts = got[0] + got[1]
        tot = fx.Float32(0.0)
        for p in range_constexpr(ROUTER_PARTS):
            tot = tot + parts[p].bitcast(fx.Float32)
        sc = _score(tot)
        # aiter's NaN guards: a NaN score weighs 0 and never wins
        biased = sc + bias
        biased = fx.isnan(biased).select(fx.Float32(float("-inf")), biased)
        fx.ptr_store(f32_key(biased).bitcast(fx.Float32), red + tid)
        fx.ptr_store(fx.isnan(sc).select(fx.Float32(0.0), sc), red + (experts + tid))


ROUTE_OLD = _os.environ.get("SGLANG_AMD_MONO_ROUTE_OLD", "0") == "1"  # TMP-RO


def stage_route(c, t):  # TMP-RO
    if const_expr(ROUTE_OLD):
        stage_route_old(c, t)
    else:
        stage_route_new(c, t)


@flyc.jit
def stage_route_old(c, t):  # TMP-RO
    """vLLM's topk_hash_softplus_sqrt for token t on wave 0 (f32 logits)."""
    lane, wave = c["lane"], c["wave"]
    experts, topk = c["rs"].experts, c["rs"].topk
    a = c["args"]
    if wave == 0:
        ept = experts // 64
        # the bias in flight before the logits' wait
        bias = [ld_f32(a["bias"], lane + 64 * i) for i in range(ept)]
        # each logit's router part sums, added in part order (vLLM's gate: f32 out)
        assert ROUTER_PARTS == 4
        ts = t - t % RDUP if const_expr(RDUP) else t
        got = c["poll"](
            [
                (c["logit"], (ts * experts + lane + 64 * i) * ROUTER_PARTS + h, 2)
                for i in range(ept)
                for h in (0, 2)
            ]
        )
        logits = []
        for i in range_constexpr(ept):
            parts = got[2 * i] + got[2 * i + 1]
            tot = fx.Float32(0.0)
            for p in range_constexpr(ROUTER_PARTS):
                tot = tot + parts[p].bitcast(fx.Float32)
            logits.append(tot)
        vals, orig, idxs = [], [], []
        for i in range_constexpr(ept):
            e = lane + 64 * i
            sc = _score(logits[i])
            # aiter's NaN guards: a NaN score weighs 0 and never wins
            orig.append(fx.isnan(sc).select(fx.Float32(0.0), sc))
            vals.append(fx.max(sc + bias[i], fx.Float32(float("-inf"))))
            idxs.append(e)
        for p, q in c["rs"].sort_net:
            sw = vals[p] < vals[q]
            vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
            orig[p], orig[q] = sw.select(orig[q], orig[p]), sw.select(orig[p], orig[q])
            idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
        cursor = fx.Int32(0)
        total = fx.Float32(0.0)
        my_w, my_id = fx.Float32(0.0), fx.Int32(0)
        for k in range_constexpr(topk):
            cv, ci, co = fx.Float32(float("-inf")), fx.Int32(0), fx.Float32(0.0)
            for i in range_constexpr(ept):
                at = cursor == i
                cv, ci, co = (
                    at.select(vals[i], cv),
                    at.select(idxs[i], ci),
                    at.select(orig[i], co),
                )
            best = butterfly(cv, (32, 16, 8, 4, 2, 1), fx.max)
            ball = ballot(cv == best)
            win = (ball == fx.Int64(0)).select(fx.Int32(0), fx.Int32(fmath.cttz(ball)))
            win_id = fx.Int32(rocdl.readlane(T.i32, ci, win))
            won = (cursor < ept) & (ci == win_id)
            mine_o = won.select(co, fx.Float32(0.0))
            w = fx.Int32(
                rocdl.readlane(T.i32, mine_o.bitcast(fx.Int32), win_id & 63)
            ).bitcast(fx.Float32)
            cursor = cursor + won.select(1, 0)
            total = total + w
            my_w = (lane == k).select(w, my_w)
            my_id = (lane == k).select(win_id, my_id)
        scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w * scale)
    gpu.barrier()


@flyc.jit
def stage_route_new(c, t):
    """vLLM's topk_hash_softplus_sqrt for token t (adapted from ROCm/ATOM's
    ``stage_route``): the scores on every wave (``route_scores``), the top-k on wave 0
    from each lane's sorted keys, a round's winner popping its lane's head."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    experts, topk = c["rs"].experts, c["rs"].topk
    route_scores(c, t)
    gpu.barrier()
    stamp(c, 72)  # TMP-TL
    if wave == 0:
        ept = experts // 64
        vals = [
            fx.ptr_load(red + (lane + 64 * i)).bitcast(fx.Int32) for i in range(ept)
        ]
        idxs = [fx.Int32(lane + 64 * i) for i in range(ept)]
        for p, q in c["rs"].sort_net:
            sw = vals[p] < vals[q]
            vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
            idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
        # round k's winner: the lowest lane holding the wave's max head, which then
        # pops its head (a lane run out takes KEY_LEAST: 64 ept >= topk, so a live
        # entry wins every round)
        assert 64 * ept >= topk
        ids = []
        for k in range_constexpr(topk):
            best = wave_max_i32(vals[0])
            win = fx.Int32(fmath.cttz(ballot(vals[0] == best)))
            ids.append(read_lane_i32(idxs[0], win))
            popped = lane == win
            reach = min(ept, topk - k)
            for j in range_constexpr(reach - 1):
                vals[j] = popped.select(vals[j + 1], vals[j])
                idxs[j] = popped.select(idxs[j + 1], idxs[j])
            if const_expr(reach == ept):
                vals[ept - 1] = popped.select(fx.Int32(KEY_LEAST), vals[ept - 1])
        my_id = ids[0]
        for k in range_constexpr(1, topk):
            my_id = (lane == k).select(ids[k], my_id)
        # lane k's winner's unbiased score, the k winners' summed in top-k order
        my_w = fx.Float32(fx.ptr_load(red + (experts + my_id)))
        total = fx.Float32(0.0)
        for k in range_constexpr(topk):
            total = total + read_lane_i32(my_w.bitcast(fx.Int32), k).bitcast(fx.Float32)
        scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
        stamp(c, 73)  # TMP-TL
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w * scale)
    gpu.barrier()


WAVE_ROUTE_PICKS = 64  # a step's picks at most for ``load_route_wave``: a lane of wave 0


def load_route(c, tab):
    """The route table in LDS ``tab``: ``load_route_wave`` for a step's picks a lane
    of one wave (one token tile), else ``load_route_bitmaps``; both lay out the same
    words."""
    rs = c["rs"]
    if const_expr(rs.picks <= WAVE_ROUTE_PICKS and not rs.multi and not ROUTE_OLD):  # TMP-RO
        load_route_wave(c, tab)
    else:
        load_route_bitmaps(c, tab)


@flyc.jit
def load_route_wave(c, tab):
    """``load_route_bitmaps``' table for a step's picks a lane of wave 0, with one
    barrier (adapted from ROCm/ATOM's ``load_route_wave``): wave 0 polls the picks'
    ids, a pick a lane, wave 1 their weights, and wave 0 alone lays out the rest
    from a sort of its lanes (``wave_route_table``)."""
    s, tid, wave = c["S"], c["tid"], c["wave"]
    lane = tid & 63
    rs = c["rs"]
    topk = rs.topk
    n = s * topk
    assert n <= WAVE_ROUTE_PICKS and 2 * WAVE_ROUTE_PICKS <= THREADS
    # thread tid's route word: wave 0 lane p pick p's id, wave 1 lane p its weight;
    # past wave 1 the last word, re-read and not stored
    pk = fx.min(lane, n - 1)
    word = pk // topk * (2 * topk) + pk % topk
    word = (tid < 64).select(word, (tid < 128).select(word + topk, fx.Int32(2 * n - 1)))
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    got = c["poll"]([(c["route"], copy_at + word, 1)])
    if (tid < 128) & (lane < n):
        fx.ptr_store(got[0][0], tab + word)
    if wave == 0:
        wave_route_table(got[0][0], lane < n, lane, n, rs, tab)
    gpu.barrier()


@flyc.jit
def wave_route_table(ids, mine, lane, n, rs, tab):
    """The route table ``load_route_bitmaps`` lays out, for a step's ``n`` picks a
    lane of one wave (lane p's pick p of expert ``ids`` where ``mine``): the picks'
    (expert, pick) keys sorted ascending are the pick order, a slot's picks by token
    ascending; a slot starts where the expert changes (adapted from ROCm/ATOM's
    ``route.wave_route_table``, one token tile)."""
    valid = popcount(ballot(mine))
    key = mine.select(ids * 64 + lane, fx.Int32(rs.experts * 64))
    key = wave_sort_ascending(key, lane, 32 if n <= 32 else 64)
    e, pick = key >> 6, key & 63
    mine = lane < valid
    # the previous position's expert (DPP wave_shr:1; lane 0 takes none)
    e_prev = dpp_i32(key, 0x138) >> 6
    start = mine & ((lane == 0) | (e != e_prev))
    starts = ballot(start)
    n_u = popcount(starts)
    below = lanes_below(starts, lane)
    slot = start.select(below, below - 1)
    if mine:
        fx.ptr_store(pick, tab + (rs.order0 + lane))
        fx.ptr_store(slot, tab + (2 * n + 1 + rs.max_u + pick))
    if start:
        fx.ptr_store(e, tab + (2 * n + 1 + slot))
        fx.ptr_store(lane, tab + (rs.first0 + slot))
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e))
    if lane == 0:
        fx.ptr_store(n_u, tab + 2 * n)
        fx.ptr_store(valid, tab + (rs.first0 + n_u))


@flyc.jit
def load_route_bitmaps(c, tab):
    """Load every token's (ids, weights) into LDS ``tab`` and build the union U and its pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    # a thread's route words in one poll batch
    idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
    for i in range_constexpr(len(idxs)):
        if idxs[i] < 2 * n:
            fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
            syncscope="workgroup",
        )
    gpu.barrier()
    base = 2 * n
    # 64 experts a wave: each chunk's counts and prefixes, then the totals of the chunks below
    chunks = experts // 64
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    count = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e * MASK_WORDS + w))
        count = count + popcount(word)
    ball = ballot(count != 0)
    # this chunk's inclusive prefixes, lanes ascending: picks, and pick tiles
    incl = lane_prefix(count, lane)
    tiles = mplan.pick_tiles(count)
    tincl = lane_prefix(tiles, lane) if rs.multi else tiles
    totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
    if (wave < chunks) & (lane == 0):
        for k in range_constexpr(3):
            fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
    gpu.barrier()
    below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]
    for j in range_constexpr(chunks - 1):
        for k in range_constexpr(3):
            v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
            below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
    n_u, first, tile0 = below_c
    slot = n_u + lanes_below(ball, lane)
    # e afresh: hoisted, its address would hold a VGPR across the prefix sums and spill
    e_at = fresh(e)
    if wave < chunks:
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(e, tab + (base + 1 + slot))
            fx.ptr_store(first + incl - count, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            # the slot's pick tiles: their first index, and each one's slot
            tf = tile0 + tincl - tiles
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        n_all = n_u + totals[0]
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(tile0 + totals[2], tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        # the tokens below t that picked this expert: the picks before tid in it
        rank = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
            lo = t - 32 * w
            keep = (lo >= 32).select(
                fx.Int32(-1),
                (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
            )
            rank = rank + popcount(word & keep)
        pos = fx.ptr_load(tab + (rs.first0 + slot)) + rank
        fx.ptr_store(tid, tab + (rs.order0 + pos))
    gpu.barrier()


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


# ---------------------------------------------------------------- shared ug
def _silu_mul(g, u):
    """vLLM's silu_and_mul_with_clamp: gate min limit, up clamped, silu rounded to bf16."""
    g = bf16_round(fx.min(g, fx.Float32(LIMIT)))
    u = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    act = bf16_round(g / (fx.Float32(1.0) + fmath.exp(-g)))
    return act * u


SHUP = int(_os.environ.get("SGLANG_AMD_MONO_SHUP", "0"))  # TMP-SHUP


@flyc.jit
def stage_shared(c, task, gops, t0, n, uops=None):
    """Shared expert gate / up rows 16 task .. for tokens t0 .. t0 + n -> silu x up -> SMID
    (``uops``: the up rows' loads already in flight, else issued after the gate's GEMV)."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    rows = None if isinstance(n, int) else n
    stamp(c, 81)  # TMP-TL
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, gops, rows=rows)
    gpu.barrier()
    stamp(c, 82)  # TMP-TL
    gate = fx.Float32(0.0)
    if tid < ROWS * n:
        gate = row_sum(red, tid % ROWS, tid // ROWS)
    gpu.barrier()
    if const_expr(uops is None):
        uops = gemv_fp8_loads(
            c, a["sgu"], a["sgu_s"], HIDDEN, d.shared_tasks + task, row_major=True
        )
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, uops, rows=rows)
    gpu.barrier()
    stamp(c, 83)  # TMP-TL
    if tid < ROWS * n:
        r = tid % ROWS
        t = plus(t0, tid // ROWS)
        up = row_sum(red, r, tid // ROWS)
        v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
        c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
        fx.ptr_store(v, c["pair"] + tid)
    gpu.barrier()
    stamp(c, 84)  # TMP-TL
    if task % 2 == 1:
        smid_quant(c, task, t0, n)
    gpu.barrier()


@flyc.jit
def smid_quant(c, task, t0, n):
    """Quantize odd shared task ``task``'s group of 32 columns (quantize_fp8) into SMQ / SMC."""
    tid, sh = c["tid"], c["d"].sh_inter
    assert c["d"].shared_tasks % 2 == 0  # tasks pair into groups
    if tid < n:
        t = plus(t0, tid)
        got = c["poll"](
            [(c["smid"], t * sh + (task - 1) * ROWS + r, 1) for r in range(ROWS)]
        )
        vals = [got[r][0].bitcast(fx.Float32) for r in range(ROWS)] + [
            fx.ptr_load(c["pair"] + (tid * ROWS + r)) for r in range(ROWS)
        ]
        amax = abs(vals[0])
        for y in vals[1:]:
            amax = fx.max(amax, abs(y))
        # vLLM's down_proj input quant (mxfp8_e4m3_quantize)
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
        g = task // 2
        for w in range_constexpr(8):
            word = fp8_pack4(*[clamp_fp8(vals[4 * w + i] * inv) for i in range(4)])
            c["put_words"](c["smq"], t * (sh // 4) + g * 8 + w, [word])
        c["put_words"](c["smc"], t * (sh // 32) + g, [code])


# ---------------------------------------------------------------- routed ug
@flyc.jit
def gemv_fp4_pair(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, scale_cols, col):
    """Run tiles rg0 and rg0 + 1 of expert e's MXFP4 weight against 16 MXFP8 rows over K slice ``ks``."""
    lane, wave = c["lane"], c["wave"]
    sl = c["wsl"] + wave * wsl_words(c["d"])
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(k, ks, slices)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    # rounds whose loads are in flight past the one computing
    ahead = max(1, slices // 2)
    ops = [
        fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[q])
        for q in range(min(ahead, len(rounds)))
    ]
    # halves: the next 4-step round's loads issued before this one computes
    early = slices == 2
    for r in range_constexpr(len(rounds)):
        sc0, st0, n, sc_steps = rounds[r]
        sv, avs = ops[r]
        if const_expr(early and r + ahead < len(rounds)):
            ops.append(
                fp4_pair_loads(
                    c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[r + ahead]
                )
            )
        if const_expr(sc_steps > 0):
            fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        sas = [
            [
                lds_u8(
                    sl,
                    scale_index(
                        t * 16 + lane % 16, (st0 + i) * 4 + lane // 16, scale_cols
                    )
                    - 128 * sc0,
                )
                for i in range(n)
            ]
            for t in range(2)
        ]
        accs = fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col)
        if const_expr(not early and r + ahead < len(rounds)):
            ops.append(
                fp4_pair_loads(
                    c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[r + ahead]
                )
            )
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def ug_rounds(k, ks, slices):
    """Return K slice ``ks``'s rounds (first scale step loaded, first step, steps, scale steps loaded).

    Halves: the 8-step scale blocks 2 r + ks, an odd last block split 4 + 4. Quarters: steps
    8 i + 2 ks and + 1 of each block i, a round loading only their scales (the shuffled
    layout keeps 2 steps' together).
    """
    blocks = k // 128 // 8
    if slices == 4:
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    if slices == 1:
        return [(fx.Int32(8 * i),) * 2 + (8, 8) for i in range(blocks)]
    assert slices == 2
    # a block's 8 steps in two 4-step rounds, the first loading its scales
    rounds = []
    for r in range(blocks // 2):
        b0 = fx.Int32(16 * r) + ks * 8
        rounds += [(b0, b0, 4, 8), (b0, b0 + 4, 4, 0)]
    if blocks % 2:
        last = (blocks - 1) * 8
        rounds.append((fx.Int32(last), fx.Int32(last) + ks * 4, 4, 8))
    return rounds


def fp4_pair_loads(
    c, w, ws, e, n_rows, k, rg0, scale_cols, sc0, st0, n, sc_steps, nbytes=None
):
    """Issue a round's loads for ``gemv_fp4_pair``: scales and both tiles' weight operands."""
    lane = c["lane"]
    sv = None
    if sc_steps:
        block = (e * n_rows + rg0 * 16) // 32 * (scale_cols * 8)
        words = sc_steps // 2
        sv = bo.buffer_load(
            rsrc(ws, nbytes),
            block + 32 * sc0 + lane * words,
            vec_width=words,
            dtype=T.i32,
            cache_modifier=CM_NT,
        )
        sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    return sv, [
        fp4_tile_weights(c, w, e, n_rows, k, rg0 + t, st0, n, nbytes=nbytes)
        for t in range(2)
    ]


def scale_block_loads(c, ws, first_row, scale_cols):
    """Issue the 16-byte loads of the 32-row E8M0 block holding ``first_row``."""
    lane = c["lane"]
    words = scale_cols * 8
    block = first_row // 32 * words
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(ws),
                block + fx.min(256 * i + lane * 4, words - 4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for i in range((words + 255) // 256)
    ]


def down_scale_words(d) -> int:
    """Return a down tile's scale block words in LDS."""
    return down_lds_words(d.down_scale_cols * 8)


def wsl_words(d) -> int:
    """Return a wave's LDS scale words."""
    return max(256, DOWN_R_MAX * down_scale_words(d))


def scale_block_store(c, svs, sl):
    """Store ``scale_block_loads``' words into this wave's LDS block ``sl``."""
    lane = c["lane"]
    for i in range_constexpr(len(svs)):
        fx.ptr_store(svs[i], sl + (256 * i + lane * 4))


def lds_scales(sl, local_row, lane, st0, blk, scale_cols):
    """Read K steps st0 .. st0 + blk's scale bytes of this lane's row from LDS."""
    out, word = [], None
    for i in range(blk):
        idx = scale_index(local_row, (st0 + i) * 4 + lane // 16, scale_cols)
        if (st0 + i) % 2 == 0 or word is None:
            word = fx.ptr_load(sl + idx // 4)
        out.append((word >> (idx % 4 * 8)) & 0xFF)
    return out


def lds_u8(ptr, i):
    return (fx.ptr_load(ptr + i // 4) >> (i % 4 * 8)) & 0xFF


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk, k_real=None, nbytes=None):
    """Issue the weight loads of expert e's tile rg, K steps st0 .. st0 + blk."""
    lane = c["lane"]
    base = e * n_rows * (k // 2) // 4  # dwords: expert e
    out = []
    for i in range_constexpr(blk):
        past = k_real is not None and ((st0 + i) * 128 + 96) >= k_real
        if const_expr(past):
            real = (st0 + i) * 128 + lane // 16 * 32 < k_real
            at = real.select(lane * 4, lane % 16 * 4)
        else:
            at = lane * 4
        v = fp4_tile_load(rsrc(w, nbytes), base, rg, k, st0 + i, at)
        if const_expr(past):
            v = real.select(v, fx.Vector.filled(4, 0, fx.Int32))
        out.append(v)
    return out


def fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col):
    """Chain ``accs`` (two tiles) through ``n`` K steps against the MXFP8 rows in LDS."""
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = lane // 16
    accs = list(accs)
    for i in range_constexpr(n):
        bv = fp8_operand(
            [
                fx.ptr_load(
                    xl + (col * x_row + (st0 + i) * 32 + 16 * h + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for h in range(2)
            ]
        )
        sb = fx.ptr_load(xsl + (col * s_row + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sas[t][i], sb, FP4, FP8)
    return accs


def fp8_operand(halves):
    """Pack a lane's MXFP8 MFMA operand of a K step from its two 16-byte halves."""
    return fx.Vector.from_elements(
        [h[d] for h in halves for d in range(4)],
        fx.Int32,
    )


def down_lds_words(n):
    """Return a down wave's LDS block of n words."""
    return -(-n // 256) * 256


def st_dev(v, region, i):
    """Store v at word i of scratch ``region`` at device scope."""
    bo.buffer_store(v, rsrc(region.value), i, cache_modifier=CM_DEV)


@flyc.jit
def take_ug_task(c):
    """Take this CTA's next ug task from the launch queue."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        task = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(task, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def stage_ug(c, task):
    """Run one ug task for a single token tile: GEMV, silu x up, MXFP8 requant into MID."""
    s, tid, lane, tab = c["S"], c["tid"], c["lane"], c["tab"]
    rs = c["rs"]
    ug_parts = rs.ug_parts
    u = task // ug_parts
    if u < c["rs"].n_union(tab, s):
        e = c["rs"].union_expert(tab, s, u)
        # the slot's picks, a column each (a column past them repeats the last)
        first = c["rs"].slot_first(tab, u)
        count = c["rs"].slot_first(tab, u + 1) - first
        pick = c["rs"].pick_at(tab, first + fx.min(lane % 16, count - 1))
        ug_pass(c, e, task % ug_parts * rs.ug_groups, first, count, pick // rs.topk)
        if const_expr(not down_y(rs)):
            publish(c["put"], c["ugf"], task, 1, tid == 0)
    gpu.barrier()


def ug_wave_pair(c, part0):
    """Return this wave's share of an ug task: (group, gate tile, K slice, in real width)."""
    wave, slices = c["wave"], c["rs"].ug_k_slices
    p = wave // (2 * slices)
    b = (part0 + p) * 2 + wave % 2
    return p, 2 * b, wave // 2 % slices, part0 + p < c["d"].inter_real // UG_PART


def ug_red_slot(rs, p, bb, ks, t):
    """Return RED's 64-lane slot of an ug task's partial."""
    return ((p * 2 + bb) * rs.ug_k_slices + ks) * 2 + t


def pairwise_sum(vs):
    """Sum ``vs`` as a balanced tree, neighbours first: (v0 + v1) + (v2 + v3)."""
    while len(vs) > 1:
        vs = [vs[i] + vs[i + 1] for i in range(0, len(vs), 2)]
    return vs[0]


def ug_tile_task(c, task):
    """Return ug task ``task``'s expert, first group, first pick and pick count."""
    tab, rs, s = c["tab"], c["rs"], c["S"]
    ug_parts = rs.ug_parts
    tile = task // ug_parts
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    return rs.union_expert(tab, s, u), task % ug_parts * rs.ug_groups, first, count


@flyc.jit
def stage_ug_tile(c, task, total):
    """Run ug task ``task`` of ``total`` for one pick tile, then the next queued task."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(lane % 16, count - 1))
    nxt = (total > BLOCKS).select(take_ug_task(c) + BLOCKS, total)
    # the epilogue's MID stores done before the flag
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)
    return nxt


@flyc.jit
def ug_pass(c, e, part0, first, count, col):
    """Run an ug task's GEMV and epilogue for the slot's picks first .. first + min(count, 16)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, d, rs = c["args"], c["d"], c["rs"]
    p, rg0, ks, real = ug_wave_pair(c, part0)
    # a group in the padding has zero weights: skip its GEMV, still write its zero MID
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    if real:
        acc = gemv_fp4_pair(
            c,
            a["w13"],
            a["w13_s"],
            e,
            2 * d.inter,
            HIDDEN,
            rg0,
            ks,
            c["xl"],
            c["xsl"],
            HIDDEN // 32,
            col,
        )
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, wave % 2, ks, t)
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (slot * 64 + lane) * 4,
        )
    gpu.barrier()
    # thread (p, j, i): group p, pick j, intermediate column 32 part + i
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


@flyc.jit
def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """Wait on each token's X8RDY, then load its MXFP8 row into LDS."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"](
            [(c["x8rdy"], c["bid"] % X8C * c["S"] + token_of(fx.min(tid, live - 1)), 1)]
        )  # TMP-X8C
    gpu.barrier()
    stamp(c, 64)  # TMP-TL
    if const_expr(X8L):  # TMP-X8L
        # every load in flight before any store, no branch: a load under a branch
        # waited for its store (a round trip a load); rows past ``live`` copy row live - 1
        assert isinstance(c["S"], int)
        rows = tile_rows(c["S"])
        ops = []
        for mb, width, dst in ((codes_mb, HIDDEN // 32, xsl), (words_mb, X8_WORDS, xl)):
            quads = width // 4
            n = rows * quads
            for i in range_constexpr(-(-n // THREADS)):
                q = tid + THREADS * i
                if const_expr(THREADS * (i + 1) > n):
                    q = fx.min(q, fx.Int32(n - 1))
                row = q // quads
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(fx.min(row, live - 1)) * width + q % quads * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                ops.append((v, dst + (row * lds_row(width) + q % quads * 4)))
        for v, at in ops:
            fx.ptr_store(v, at)
    else:
        for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
            quads = width // 4
            for i in range_constexpr(-(-TILE * quads // THREADS)):
                q = tid + THREADS * i
                row = q // quads
                if (q < TILE * quads) & (row < live):
                    v = fx.Vector(
                        bo.buffer_load(
                            rsrc(c[mb].value),
                            token_of(row) * width + q % quads * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))
    gpu.barrier()


def gather_x8r(c, first, count):
    """Load the X8R rows of the slot's picks first .. first + min(count, 16) into LDS."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        return c["rs"].pick_at(tab, first + fx.min(j, count - 1)) // topk

    load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], token, fx.min(count, TILE))


@flyc.jit
def ug_epilogue(c, part0, idx, first, count):
    """Quantize thread ``idx``'s silu x up value into MID, its group's scale code into MIDS."""
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    cols = rs.tile_picks
    if idx < rs.ug_groups * cols * UG_PART:
        p = idx // (cols * UG_PART)
        part = part0 + p
        t = idx % (cols * UG_PART) // UG_PART
        i = idx % UG_PART
        tile = i // 16
        r = i % 16
        at = (16 * (r // 4) + t) * 4 + r % 4
        g, up = [
            pairwise_sum(
                [
                    fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, t) * 64 * 4 + at)
                    for ks in range(rs.ug_k_slices)
                ]
            )
            for t in range(2)
        ]
        gc = fx.min(g, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        # stage-2 input quant (fused_mx_quant_moe_sort): amax floored 1e-10, ceil code, RNE
        v = bf16_round(gc * sig * uc)
        amax = fx.max(butterfly(abs(v), (1, 2, 4, 8, 16), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
        nb = [
            lane_gather(q8.bitcast(fx.Int32), fx.min(lane + q, 63)).bitcast(fx.Float32)
            for q in range(1, 4)
        ]
        # 4 threads' bytes -> one word
        word = fp8_pack4(q8, *nb)
        row = first + t
        at = row * d.mid_words + part * 8 + i // 4
        if const_expr(down_y(rs)):
            # tagged pairs: a down unit polls its slot's rows themselves (``load_mid_rows``),
            # no flag and no store drain before one
            if (i % 4 == 0) & (t < count):
                c["put_words"](c["mid"], at, [word])
            if (i == 0) & (t < count):
                c["put"](c["mids"], mid_code_index(d, row, part), code)
        else:
            if (i % 4 == 0) & (t < count):
                st_dev(word, c["mid"], at)
            if (i == 0) & (t < count):
                st_dev(code, c["mids"], mid_code_index(d, row, part))


UGD = int(_os.environ.get("SGLANG_AMD_MONO_UGD", "0"))  # TMP-UGD
UGDA = int(_os.environ.get("SGLANG_AMD_MONO_UGDA", "0"))  # TMP-UGD


def ug_seg(c, task):
    """TMP-UGD: one-tile ug task ``task``'s (expert, part0, first, count, col), its slot
    clamped into U (a task past U: its loads out of range, its pass skipped)."""
    s, lane, tab, rs = c["S"], c["lane"], c["tab"], c["rs"]
    u = fx.min(task // rs.ug_parts, rs.n_union(tab, s) - 1)
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    pick = rs.pick_at(tab, first + fx.min(lane % 16, count - 1))
    e = rs.union_expert(tab, s, u)
    return e, task % rs.ug_parts * rs.ug_groups, first, count, pick // rs.topk


def ug2_begin(c, segs, live2):
    """TMP-UGD: the two tasks' pass state, the first rounds' loads issued."""
    a, d, rs = c["args"], c["d"], c["rs"]
    assert rs.ug_groups == 1 and rs.ug_parts == d.inter_real // UG_PART
    slices = rs.ug_k_slices
    infos = [ug_wave_pair(c, seg[1]) for seg in segs]
    rounds = ug_rounds(HIDDEN, infos[0][2], slices)
    st = {
        "segs": segs,
        "infos": infos,
        "rounds": rounds,
        "ahead": UGDA if UGDA else max(1, slices // 2),
        "nb2": live2.select(fx.Int64(0xFFFFFFFF), fx.Int64(0)),
        "ops": [],
    }
    first = len(rounds) if UGD == 2 else 2 * len(rounds)
    for g in range_constexpr(min(st["ahead"], first)):
        st["ops"].append(ug2_issue(c, st, g))
    return st


def ug2_issue(c, st, g):
    """TMP-UGD: the loads of the pass's round ``g`` (task g // rounds)."""
    a, d = c["args"], c["d"]
    nr = len(st["rounds"])
    i, r = g // nr, g % nr
    return fp4_pair_loads(
        c,
        a["w13"],
        a["w13_s"],
        st["segs"][i][0],
        2 * d.inter,
        HIDDEN,
        st["infos"][i][1],
        HIDDEN // 32,
        *st["rounds"][r],
        nbytes=None if i == 0 else st["nb2"],
    )


def ug2_seg(c, st, i):
    """TMP-UGD: task i's rounds (the next rounds' loads, the second task's too, issued
    as they go), then its RED partials and epilogue."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    rs = c["rs"]
    sl = c["wsl"] + wave * wsl_words(c["d"])
    rounds, ahead, ops = st["rounds"], st["ahead"], st["ops"]
    nr = len(rounds)
    e, part0, first, count, col = st["segs"][i]
    p, rg0, ks, real = st["infos"][i]
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    if const_expr(UGD == 2 and i > 0):
        for g in range_constexpr(nr, nr + min(ahead, nr)):
            ops.append(ug2_issue(c, st, g))
    for r in range_constexpr(nr):
        g = i * nr + r
        sc0, st0, n, sc_steps = rounds[r]
        sv, avs = ops[g]
        if const_expr(sc_steps > 0):
            fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        sas = [
            [
                lds_u8(
                    sl,
                    scale_index(
                        t * 16 + lane % 16, (st0 + j) * 4 + lane // 16, HIDDEN // 32
                    )
                    - 128 * sc0,
                )
                for j in range(n)
            ]
            for t in range(2)
        ]
        accs = fp4_pair_mfma(c, HIDDEN, c["xl"], c["xsl"], st0, n, avs, sas, accs, col)
        if const_expr(g + ahead < 2 * nr and (UGD != 2 or (g + ahead) // nr == i)):
            ops.append(ug2_issue(c, st, g + ahead))
    if const_expr(i > 0):
        # the first task's epilogue done reading RED
        gpu.barrier()
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, wave % 2, ks, t)
        fx.ptr_store(accs[t], red + (slot * 64 + lane) * 4)
    gpu.barrier()
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + c["tid"], first, count)


@flyc.jit
def stage_ug2(c, t1, t2):
    """TMP-UGD: one-tile ug tasks t1 and t2 in one pass, t2's first rounds' loads in
    flight through t1's epilogue (t2 past U: no traffic, its pass skipped)."""
    rs, s, tab = c["rs"], c["S"], c["tab"]
    nu = rs.n_union(tab, s)
    if t1 // rs.ug_parts < nu:
        live2 = t2 // rs.ug_parts < nu * (0 if UGD == 3 else 1)
        st = ug2_begin(c, [ug_seg(c, t1), ug_seg(c, t2)], live2)
        ug2_seg(c, st, 0)
        if const_expr(UGD != 3):
            if live2:
                ug2_seg(c, st, 1)
    gpu.barrier()


# ---------------------------------------------------------------- down
@flyc.jit
def stage_down(c, tasks):
    """Run the CTA's down tasks: routed experts of U, the shared expert, their sum pushed to every rank."""
    s, wave, tab, d = c["S"], c["wave"], c["tab"], c["d"]
    n = len(tasks)
    nu = c["rs"].n_union(tab, s)
    sl = c["wsl"] + wave * wsl_words(d)
    sw = down_scale_words(d)
    # slots of U a round: the loads of a round stay the same
    slots = DOWN_R_MAX // n
    per_round = WAVES * slots
    rounds = (nu + per_round - 1) // per_round
    # the shared expert's down projection first: its input is ready long before the routed results
    down_shared(c, tasks)
    for rnd in range(0, rounds, 1):
        us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
        ucs = [fx.min(u, nu - 1) for u in us]
        firsts = [c["rs"].slot_first(tab, u) for u in ucs]
        # wait only on this round's slots' ug tasks; their flags' first loads go out ahead of
        # the round's weights (loads return in issue order: behind them, a flag set long
        # before would wait for every weight)
        flags = [(c["ugf"], f, 1) for f in down_ug_flags(c, ucs)]
        first = c["poll_issue"](flags)
        svs, avs = down_weights(c, tasks, rnd, slots, nu)
        c["poll_wait"](flags, first)
        counts = [c["rs"].slot_first(tab, u + 1) - f for u, f in zip(ucs, firsts)]
        mids = [mid_operands(c, f, k) for f, k in zip(firsts, counts)]
        for q in range_constexpr(len(svs)):
            scale_block_store(c, svs[q], sl + q * sw)
        for i in range_constexpr(slots):
            for j in range_constexpr(n):
                down_mfma(
                    c,
                    j,
                    tasks[j],
                    sl + (j * slots + i) * sw,
                    mids[i],
                    firsts[i],
                    counts[i],
                    avs[j * slots + i],
                    us[i] < nu,
                )
            # a slot of more than 16 picks: its next pick tile's rows
            if const_expr(s > TILE):
                for j0 in range_constexpr(TILE, s, TILE):
                    if j0 < counts[i]:
                        more = mid_operands(c, firsts[i] + j0, counts[i] - j0)
                        for j in range_constexpr(n):
                            down_mfma(
                                c,
                                j,
                                tasks[j],
                                sl + (j * slots + i) * sw,
                                more,
                                firsts[i] + j0,
                                counts[i] - j0,
                                avs[j * slots + i],
                                us[i] < nu,
                            )
    gpu.barrier()
    for t0, nn in token_tiles(s):
        for j in range_constexpr(n):
            down_combine(c, tasks[j], j, t0, nn)


@flyc.jit
def take_down_rank(c):
    """Return this CTA's arrival rank at the down stage."""
    if c["tid"] == 0:
        at = c["dq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        rank = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(rank, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


def down_weights(c, tasks, rnd, slots, nu):
    """Issue ``stage_down`` round ``rnd``'s scale and weight loads; a slot past U reloads the last."""
    s, wave, tab, a, d = c["S"], c["wave"], c["tab"], c["args"], c["d"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    es = [c["rs"].union_expert(tab, s, fx.min(u, nu - 1)) for u in us]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + task * 16, d.down_scale_cols)
        for task in tasks
        for e in es
    ]
    avs = [
        fp4_tile_weights(
            c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128, d.inter_real
        )
        for task in tasks
        for e in es
    ]
    return svs, avs


def mid_operands(c, first, count):
    """Load the MFMA B operands of picks first .. first + min(count, 16) from MID into registers."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = first + fx.min(lane % 16, count - 1)
    steps = d.inter // 128
    # a constant offset after an opaque lane word folds into the immediate (no extra VGPR)
    lane_word = fresh(row * d.mid_words + j * 4)
    bvs = []
    for st in range_constexpr(steps):
        halves = []
        for h in range_constexpr(2):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c["mid"].value),
                    lane_word + (st * 32 + 16 * h),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                # MID past the real intermediate is stale: zero it, as NaN * a zero weight is NaN
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = past.select(fx.Vector.filled(4, 0, fx.Int32), v)
            halves.append(v)
        bvs.append(fp8_operand(halves))
    # this lane's codes, one a K step, contiguous in MIDS: 4 a load
    base = mid_code_index(d, row, j)
    sbs = []
    for w0 in range_constexpr(0, steps, 4):
        n = min(4, steps - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value),
            base + w0,
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(n == 1):
            sbs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sbs += [v[k] for k in range(n)]
    for st in range_constexpr(steps):
        if const_expr((st + 1) * 128 > d.inter_real):
            # a group past the real intermediate has no code written either
            past = (4 * st + j) * 32 >= d.inter_real
            sbs[st] = past.select(fx.Int32(UNIT_SCALE), sbs[st])
    return bvs, sbs


def mid_code_index(d, row, group):
    """Return the MIDS word of pick row ``row``'s MXFP8 group ``group``."""
    steps = d.inter // 128
    return row * (d.inter // 32) + group % 4 * steps + group // 4


def down_ug_flags(c, ucs):
    """Return this lane's ug flags of a down round's slots."""
    rs = c["rs"]
    ug_parts = rs.ug_parts
    per_slot = rs.slot_tiles * ug_parts if rs.multi else ug_parts
    n = len(ucs) * per_slot
    return [
        _down_ug_flag(c, ucs, fx.min(c["lane"] + 64 * j, n - 1), per_slot)
        for j in range(-(-n // 64))
    ]


def _down_ug_flag(c, ucs, f, per_slot):
    rs, tab = c["rs"], c["tab"]
    ug_parts = rs.ug_parts
    mine = ucs[0]
    for i in range_constexpr(1, len(ucs)):
        mine = (f // per_slot == i).select(ucs[i], mine)
    if const_expr(not rs.multi):
        return mplan.ug_flag(mine, f % ug_parts, ug_parts)
    tile0 = rs.tile_first(tab, mine)
    tiles = rs.tile_first(tab, mine + 1) - tile0
    return mplan.ug_flag(
        mplan.polled_tile(tile0, tiles, f % per_slot // ug_parts),
        f % ug_parts,
        ug_parts,
    )


@flyc.jit
def down_shared(c, tasks):
    """Run the shared expert's down projection of ``tasks``' rows for every token into LDS."""
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    a = c["args"]
    shops = [
        gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=True)
        for task in tasks
    ]
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        for j in range_constexpr(len(tasks)):
            gemv_fp8_mfmas(
                c, d.sh_inter, c["shared_xl"], c["shared_xsl"], red, shops[j], rows=nn
            )
            gpu.barrier()
            if tid < ROWS * nn:
                v = row_sum(red, tid % ROWS, tid // ROWS)
                at = (j * s + plus(t0, tid // ROWS)) * ROWS + tid % ROWS
                fx.ptr_store(bf16_round(v).bitcast(fx.Int32), c["sdl"] + at)
            gpu.barrier()


@flyc.jit
def down_combine(c, task, j, t0, n):
    """Down task ``task`` for tokens t0 .. t0 + n: routed sum in top-k order plus shared, pushed to every rank."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    topk = c["rs"].topk
    if tid < ROWS * n:
        r = tid % ROWS
        tl = tid // ROWS
        t = plus(t0, tl)
        shared = fx.ptr_load(c["sdl"] + ((j * s + t) * ROWS + r)).bitcast(fx.Float32)
        # aiter's stage 2 rounds to bf16 at every add; here in top-k order
        routed = fx.Float32(0.0)
        for k in range_constexpr(topk):
            w = c["rs"].route_w(tab, s, t, k)
            v = contrib_load(c, j, (t * topk + k) * 16 + r)
            routed = bf16_round(routed + bf16_round(v * w))
        fx.ptr_store(bf16_round(routed + shared), c["pair"] + tid)
    gpu.barrier()
    sent = c.get("sffn") is not None
    span = c.get("shard_span")
    if tid < ROWS * n // 2:
        rp = tid % (ROWS // 2)
        tl = tid // (ROWS // 2)
        t = plus(t0, tl)
        v0 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp))
        v1 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp + 1))
        col = task * ROWS + 2 * rp
        own = c["own"]
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(sent and span is not None):
                # aklr shard: to the column's owner alone (``MonoBuild.shard_f``)
                if col // span == p:
                    put_sent(
                        preg(c["peer_addr"](p), c["sffn"], "sffn"),
                        region_pair(c["rank"], t, s, col),
                        sent_word(bf16_pair(v0, v1).bitcast(fx.Int32)),
                    )
            elif const_expr(sent):
                put_sent(
                    preg(c["peer_addr"](p), c["sffn"], "sffn"),
                    region_pair(c["rank"], t, s, col),
                    sent_word(bf16_pair(v0, v1).bitcast(fx.Int32)),
                )
            elif const_expr(own is None):
                c["put_bf"](dst, 2 * region_pair(c["rank"], t, s, col), [v0, v1])
                if const_expr(BWDUP & 2):  # TMP-BW
                    c["put_bf"](preg(c["alt_addr"](p), c["ffn_off"], "ffn"), 2 * region_pair(c["rank"], t, s, col), [v0, v1])  # TMP-BW
            else:
                # token parallel: to the row's owner alone, at its row there
                if t // own == p:
                    pair = region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])
    gpu.barrier()


@flyc.jit
def down_mfma(c, j, task, sl, mid, first, count, av, live):
    """Run down task ``task``'s routed MFMA on one slot of U."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    sas = lds_scales(
        sl, task % 2 * 16 + lane % 16, lane, 0, d.inter // 128, d.down_scale_cols
    )
    jj = lane % 16
    col = fx.min(jj, count - 1)
    bvs, sbs = mid
    # the K steps on DOWN_CHAINS accumulators in turn, summed in order
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * (lane // 16) + q
        if live & (jj < count):
            contrib_store(c, j, pick * 16 + r, acc[q])


def contrib_store(c, j, i, v):
    """Task j's routed contribution word i (``[pick (t, k)][16 rows]`` f32 bits)."""
    fx.ptr_store(v.bitcast(fx.Int32), c["contrib"] + (j * c["rs"].picks * 16 + i))


def contrib_load(c, j, i):
    return fx.ptr_load(c["contrib"] + (j * c["rs"].picks * 16 + i)).bitcast(fx.Float32)


# ------------------------------------------------------- down by queue units
# One token tile (ROCm/ATOM's ``RouteShape.down_y``): the routed experts' (slot, hidden
# block) units, then the shared expert's, from the launch's down queue as the CTAs reach
# down -- a CTA whose ug ended last finds the queue empty, where a fixed task a CTA left
# the 64 CTAs with two tasks ending the stage. Each unit waits on its own slot's ug
# flags alone. A pick's bf16 contribution goes to DY, the shared rows to SDO (tagged
# pairs), and every CTA then combines an equal range of the pairs.
SHARED_DOWN_TASKS = 2
# a routed unit's weight tiles a wave holds (a 16-row task's K steps each)
DOWN_Y_WAVE_TILES = 20


def down_y(rs) -> bool:
    """Whether the down stage runs by queue units (``run_down_y``): one token tile."""
    return not rs.multi


def down_y_wave_tasks(d) -> int:
    """A routed unit's adjacent 16-row tasks a wave: whole 32-row scale blocks,
    ``DOWN_R_MAX`` blocks at most, their weights within DOWN_Y_WAVE_TILES."""
    fit = DOWN_Y_WAVE_TILES // (d.inter // 128) // 2 * 2
    return max(2, min(2 * DOWN_R_MAX, fit))


def down_y_unit_blocks(d) -> int:
    """A slot's routed units (hidden blocks of ``down_y_wave_tasks`` tasks a wave)."""
    n = WAVES * down_y_wave_tasks(d)
    assert DOWN_TASKS % n == 0, (DOWN_TASKS, n)
    return DOWN_TASKS // n


def down_y_pairs(s) -> int:
    """The combine's pairs: rows 2 rp, 2 rp + 1 of every down task for every token."""
    return DOWN_TASKS * s * (ROWS // 2)


def down_y_cta_pairs(s) -> int:
    """A CTA's contiguous share of ``down_y_pairs``."""
    return -(-down_y_pairs(s) // BLOCKS)


@flyc.jit
def take_down_unit(c):
    """This CTA's next down unit from the launch's queue (DQ, a word a tag)."""
    gpu.barrier()
    if c["tid"] == 0:
        at = c["dq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        unit = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(unit, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def run_down_y(c):
    """Down by queue units, then this CTA's range of the combine."""
    s, tid, d, rs, tab = c["S"], c["tid"], c["d"], c["rs"], c["tab"]
    routed = rs.n_union(tab, s) * down_y_unit_blocks(d)
    total = routed + DOWN_TASKS // SHARED_DOWN_TASKS
    sl = c["wsl"] + c["wave"] * wsl_words(d)
    unit = fx.Int32(-1)
    while unit < total:
        # -1: none taken yet
        if unit >= 0:
            stamp(c, 71)  # TMP-TL
            if unit < routed:
                down_y_unit(c, unit, sl)
            if unit >= routed:
                shared_down_unit(c, unit - routed)
        unit = take_down_unit(c)
    stamp(c, 70)  # TMP-TL
    per_cta = down_y_cta_pairs(s)
    first = c["bid"] * per_cta
    for pas in range_constexpr(0, per_cta, THREADS):
        k = plus(pas, tid)
        idx = first + k
        down_y_combine(c, idx, (k < per_cta) & (idx < down_y_pairs(s)))
    gpu.barrier()


@flyc.jit
def down_y_unit(c, unit, sl):
    """Routed unit ``unit`` (slot ``unit // down_y_unit_blocks`` of U, a hidden block):
    a wave its ``down_y_wave_tasks`` adjacent 16-row tasks -- the slot's ug flags'
    first poll issued ahead of the scale blocks and weights, checked behind them --
    every task's chains over K, then each pick's bf16(v w) to DY."""
    tab, d, a, rs, s = c["tab"], c["d"], c["args"], c["rs"], c["S"]
    n_tasks, blocks = down_y_wave_tasks(d), down_y_unit_blocks(d)
    u = unit // blocks
    task0 = (unit % blocks * WAVES + c["wave"]) * n_tasks
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    e = rs.union_expert(tab, s, u)
    nst = d.inter // 128
    sw = down_scale_words(d)

    def issue():
        svs = [
            scale_block_loads(
                c, a["w2_s"], e * HIDDEN + (task0 + 2 * b) * 16, d.down_scale_cols
            )
            for b in range(n_tasks // 2)
        ]
        avs = [
            fp4_tile_weights(
                c, a["w2"], e, HIDDEN, d.inter, task0 + j, 0, nst, d.inter_real
            )
            for j in range(n_tasks)
        ]
        return svs, avs

    svs, avs = load_mid_rows(c, first, count, issue)
    mid = mid_lds_operands(c, count)
    for b in range_constexpr(len(svs)):
        scale_block_store(c, svs[b], sl + b * sw)
    # every task's chains before any DY store: a store ahead of a load's wait holds it
    accs = [
        down_y_chains(c, j % 2 * 16, sl + j // 2 * sw, mid, avs[j])
        for j in range(n_tasks)
    ]
    for j in range_constexpr(n_tasks):
        down_store_y(c, accs[j], task0 + j, first, count)
    gpu.barrier()


def load_mid_rows(c, first, count, between):
    """The MID rows of a slot's picks first .. first + count into LDS rows 0 .. of
    ``dml`` / ``dmsl`` at the ``lds_row`` stride: what ug puts, polled (tagged pairs) --
    a row's words of the real width (two a spec) and its real groups' codes -- and the
    padding to ``inter`` (ug writes none) zeroed: a zero weight does not mask a NaN byte.
    ``between``: loads issued after the poll's first pass and before its check, their
    values returned."""
    d, tid = c["d"], c["tid"]
    words, real_words = d.mid_words, d.inter_real // 4
    groups, steps = d.inter // 32, d.inter // 128
    real_groups = d.inter_real // 32
    assert real_words % 2 == 0
    specs, stores = [], []
    units = TILE * real_words // 2
    for i in range(-(-units // THREADS)):
        unit = fx.min(tid + THREADS * i, units - 1)
        r, w = unit // (real_words // 2), unit % (real_words // 2) * 2
        row = first + fx.min(r, count - 1)
        specs.append((c["mid"], row * words + w, 2))
        live = (tid + THREADS * i < units) & (r < count)
        stores.append((c["dml"] + (r * lds_row(words) + w), live, None))
    for i in range(-(-TILE * groups // THREADS)):
        e = fx.min(tid + THREADS * i, TILE * groups - 1)
        r, p = e // groups, e % groups
        real = p % steps * 4 + p // steps < real_groups
        row = first + fx.min(r, count - 1)
        # a padding group's position polls the row's first code instead
        specs.append((c["mids"], row * groups + real.select(p, fx.Int32(0)), 1))
        live = (tid + THREADS * i < TILE * groups) & (r < count)
        stores.append((c["dmsl"] + (r * lds_row(groups) + p), live, real))
    pend = c["poll_issue"](specs)
    extra = between()
    got = c["poll_wait"](specs, pend)
    for (at, live, real), v in zip(stores, got):
        if real is None:
            put_lds_live(at, fx.Vector.from_elements(v, fx.Int32), live)
        else:
            put_lds_live(at, real.select(v[0], fx.Int32(UNIT_SCALE)), live)
    pad = words - real_words
    if const_expr(pad > 0):
        for i in range(-(-TILE * pad // THREADS)):
            e = fx.min(tid + THREADS * i, TILE * pad - 1)
            at = c["dml"] + (e // pad * lds_row(words) + real_words + e % pad)
            put_lds_live(at, fx.Int32(0), tid + THREADS * i < TILE * pad)
    gpu.barrier()
    return extra


@flyc.jit
def put_lds_live(ptr, v, live):
    if live:
        fx.ptr_store(v, ptr)


def mid_lds_operands(c, count):
    """``mid_operands``' B operands from the LDS rows ``load_mid_rows`` left."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = fx.min(lane % 16, count - 1)
    steps = d.inter // 128
    words = fresh(row * lds_row(d.mid_words) + j * 4)
    vec4 = fx.Vector.make_type(4, fx.Int32)
    bvs = [
        fp8_operand(
            [
                fx.ptr_load(c["dml"] + (words + (st * 32 + 16 * h)), result_type=vec4)
                for h in range(2)
            ]
        )
        for st in range(steps)
    ]
    codes = row * lds_row(d.inter // 32) + j * steps
    sbs = [fx.Int32(fx.ptr_load(c["dmsl"] + (codes + st))) for st in range(steps)]
    return bvs, sbs


def down_y_chains(c, row0, sl, mid, av):
    """A task's chains over K against the slot's B operands, summed in order (its scale
    rows at ``row0`` of the 32-row block in ``sl``)."""
    lane, d = c["lane"], c["d"]
    sas = lds_scales(sl, row0 + lane % 16, lane, 0, len(av), d.down_scale_cols)
    bvs, sbs = mid
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    return acc


@flyc.jit
def down_store_y(c, acc, task, first, count):
    """Each of picks first .. first + min(count, 16)'s contribution bf16(v w) to rows
    16 task .. as tagged pairs in DY (``down_y_combine`` polls them)."""
    lane, tab, s, rs = c["lane"], c["tab"], c["S"], c["rs"]
    jj = lane % 16
    col = fx.min(jj, count - 1)
    pick = rs.pick_at(tab, first + col)
    w = rs.route_w(tab, s, pick // rs.topk, pick % rs.topk)
    # rows r .. r + 3 (r = 4 (lane // 16)): two words, one 16-byte put
    words = [bf16_pair(acc[q] * w, acc[q + 1] * w).bitcast(fx.Int32) for q in (0, 2)]
    if jj < count:
        at = pick * (HIDDEN // 2) + (task * ROWS + 4 * (lane // 16)) // 2
        c["put_words"](c["dy"], at, words)


@flyc.jit
def shared_down_unit(c, k):
    """Down tasks SHARED_DOWN_TASKS k .. of the shared expert for every token, bf16 ->
    SDO [task][token][16 rows] as tagged pairs; the words held to the unit's end."""
    s, tid, red, d, a = c["S"], c["tid"], c["red"], c["d"], c["args"]
    tasks = [k * SHARED_DOWN_TASKS + j for j in range(SHARED_DOWN_TASKS)]
    shops = [
        gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, t, row_major=True)
        for t in tasks
    ]
    rp, tl = tid % (ROWS // 2), tid // (ROWS // 2)
    held = []
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        for j in range_constexpr(len(tasks)):
            gemv_fp8_mfmas(
                c, d.sh_inter, c["shared_xl"], c["shared_xsl"], red, shops[j], rows=nn
            )
            gpu.barrier()
            word = fx.Int32(0)
            if tid < ROWS * nn // 2:
                v0 = bf16_round(row_sum(red, 2 * rp, tl))
                v1 = bf16_round(row_sum(red, 2 * rp + 1, tl))
                word = bf16_pair(v0, v1).bitcast(fx.Int32)
            held.append((j, t0, nn, word))
            gpu.barrier()
    for j, t0, nn, word in held:
        if tid < ROWS * nn // 2:
            at = (tasks[j] * s + plus(t0, tl)) * (ROWS // 2) + rp
            c["put_words"](c["sdo"], at, [word])


@flyc.jit
def down_y_combine(c, idx, live):
    """Pair ``idx`` of ``down_y_pairs`` (task-major, then token, then rp): its top-k
    picks' contributions polled from DY and summed in f32 in top-k order, then the
    shared expert's (SDO), one bf16 rounding, pushed to every rank (token parallel:
    the row's owner)."""
    s, d = c["S"], c["d"]
    topk = c["rs"].topk
    per_task = s * (ROWS // 2)
    sent = c.get("sffn") is not None
    span = c.get("shard_span")
    if live:
        task = idx // per_task
        rem = idx % per_task
        t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
        col = task * ROWS + 2 * rp
        got = c["poll"](
            [(c["dy"], (t * topk + k) * (HIDDEN // 2) + col // 2, 1) for k in range(topk)]
            + [(c["sdo"], (task * s + t) * (ROWS // 2) + rp, 1)]
        )
        r0, r1 = fx.Float32(0.0), fx.Float32(0.0)
        for k in range_constexpr(topk):
            r0 = r0 + bf_lo(got[k][0])
            r1 = r1 + bf_hi(got[k][0])
        v0 = bf16_round(r0 + bf_lo(got[topk][0]))
        v1 = bf16_round(r1 + bf_hi(got[topk][0]))
        own = c["own"]
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(sent and span is not None):
                # aklr shard: to the column's owner alone (``MonoBuild.shard_f``)
                if col // span == p:
                    put_sent(
                        preg(c["peer_addr"](p), c["sffn"], "sffn"),
                        region_pair(c["rank"], t, s, col),
                        sent_word(bf16_pair(v0, v1).bitcast(fx.Int32)),
                    )
            elif const_expr(sent):
                put_sent(
                    preg(c["peer_addr"](p), c["sffn"], "sffn"),
                    region_pair(c["rank"], t, s, col),
                    sent_word(bf16_pair(v0, v1).bitcast(fx.Int32)),
                )
            elif const_expr(own is None):
                c["put_bf"](dst, 2 * region_pair(c["rank"], t, s, col), [v0, v1])
                if const_expr(BWDUP & 2):  # TMP-BW
                    c["put_bf"](preg(c["alt_addr"](p), c["ffn_off"], "ffn"), 2 * region_pair(c["rank"], t, s, col), [v0, v1])  # TMP-BW
            else:
                if t // own == p:
                    pair = region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])


BWDUP = int(_os.environ.get("SGLANG_AMD_MONO_BWDUP", "0"))  # TMP-BW
RDUP = int(_os.environ.get("SGLANG_AMD_MONO_ROUTE_DUP", "0"))  # TMP-RD
RPS = int(_os.environ.get("SGLANG_AMD_MONO_RPS", "0"))  # TMP-RPS
RPX = int(_os.environ.get("SGLANG_AMD_MONO_RPX", "0"))  # TMP-RPX
RPRE = int(_os.environ.get("SGLANG_AMD_MONO_RPRE", "1"))  # TMP-RPRE


# ---------------------------------------------------------------- loaders


@flyc.jit
def load_smid_tile(c, t0, n, groups):
    """Load the shared expert's MXFP8 intermediate of tokens t0 .. t0 + n into LDS."""
    tid, words = c["tid"], c["d"].sh_inter // 4
    poll_copy(
        c,
        tid,
        THREADS,
        [
            (c["smq"], lambda u: plus(t0 * words, u), n * words, c["shared_xl"], words),
            (
                c["smc"],
                lambda u: plus(t0 * groups, u),
                n * groups,
                c["shared_xsl"],
                groups,
            ),
        ],
    )
    gpu.barrier()


# ---------------------------------------------------------------- reduce
@flyc.jit
def stage_reduce(c, task):
    """Sum columns ``RED_COLS`` task .. of the TP partials in rank order, fp32 -> bf16 -> ``out``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * RED_COLS // 2, THREADS):
        reduce_pair(c, task, pas + tid)


@flyc.jit
def reduce_pair(c, task, idx):
    """Thread ``idx``'s column pair of token ``idx // (RED_COLS // 2)``."""
    s, tp = c["S"], c["d"].tp
    a = c["args"]
    sent = c.get("sffn") is not None
    if idx < s * RED_COLS // 2:
        t = idx // (RED_COLS // 2)
        col = task * RED_COLS + 2 * (idx % (RED_COLS // 2))
        if const_expr(sent):
            own = preg(c["sym"], c["sffn"], "sffn")
            acc0, acc1 = sum_sent(own, lambda src: region_pair(src, t, s, col), tp)
        else:
            own = preg(c["sym"], c["ffn_off"], "ffn")
            acc0, acc1 = sum_partials(
                c["poll"], own, lambda src: region_pair(src, t, s, col), tp
            )
        bo.buffer_store(acc0.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col)
        bo.buffer_store(acc1.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col + 1)


def moe_smem(s, rs):
    """The MoE stages' LDS."""

    @fx.struct
    class Smem:
        # an ug task's partial C: 2 tiles a wave (``ug_red_slot``)
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        tab: fx.Array[fx.Int32, rs.tab_words, 16]
        pair: fx.Array[fx.Float32, ROWS * s, 16]
        # one stage's buffers at a time (``stage_lds``)
        stage: fx.Array[fx.Int32, sum(stage_lds(s, rs)["words"].values()), 16]

    return Smem


def stage_lds(s, rs):
    """Word offsets into ``Smem.stage`` of the buffers that only one stage reads."""
    d = rs.dims
    # the x tile the shared / ug stages hold (every token's up to one tile)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    contrib = 2 * rs.picks * 16  # two down tasks' at most
    offsets = {
        "x8l": 0,
        "x8sl": x8,
        "wsl": 0,
        "x8rl": wsl,
        "x8rsl": wsl + x8,
        "shared_xl": wsl,
        "shared_xsl": wsl + shared_xl,
        "contrib": wsl + shared_xl + shared_xsl,
        "sdl": wsl + shared_xl + shared_xsl + contrib,
    }
    words = {
        "shared": x8 + groups,
        "ug": wsl + x8 + groups,
        "down": wsl + shared_xl + shared_xsl + contrib + 2 * s * ROWS,
    }
    if rs.router_reads_seam:
        # the router's normalized x part, a token a row, then the tokens' rstd
        offsets["rxl"] = 0
        words["router"] = rs.router_groups[1] * (lds_row(ROUTER_K // 2) + 1)
    if down_y(rs):
        # a down unit's MID rows and codes (``load_mid_rows``), past the shared tile
        dml = TILE * lds_row(d.mid_words)
        offsets["dml"] = wsl + shared_xl + shared_xsl
        offsets["dmsl"] = offsets["dml"] + dml
        words["down_y"] = offsets["dmsl"] + TILE * lds_row(d.inter // 32)
    return {"offsets": offsets, "words": {"all": max(words.values())}}


def moe_context(s, rs, lds, mb, bases, layout, scratch, args, rank, sym, copies=None):
    """Return the MoE stages' context: LDS, mailbox, scratch regions and arguments;
    ``copies``: the dual regions' copy word offsets (``layer.dual_copies``)."""
    tid = fresh(fx.thread_idx.x)
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "tab": lds.tab.ptr,
        "pair": lds.pair.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "poll_issue": mb.poll_issue,
        "poll_wait": mb.poll_wait,
        "tag": mb.tag,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": sym,
        "ffn_off": peer_offsets(s, rs.tp)["ffn"],
        # token parallel: the down sums to each row's owner, ``own`` rows a rank
        "own": None,
        "rs": rs,
        "d": rs.dims,
        "args": args,
    }
    for name, off in stage_lds(s, rs)["offsets"].items():
        c[name] = lds.stage.ptr + off
    for region, (off, _) in layout.items():
        c[region] = (
            dreg(scratch, off, region, copies[region])
            if copies and region in copies
            else sreg(scratch, off, region)
        )
    return c


UGP = int(_os.environ.get("SGLANG_AMD_MONO_UGP", "0"))  # TMP-UGP
UGW = int(_os.environ.get("SGLANG_AMD_MONO_UGW", "0"))  # TMP-UGW


def ug_rank(rs, bid, s, late):
    """TMP-UGP: one token tile, CTA ``bid``'s first ug task: the CTAs free of other
    MoE work first, then the gate and router CTAs, the xq CTAs, the route CTAs last
    (they reach the ug stage last); a shared-unit CTA ``BLOCKS - shared_units`` up."""
    free = BLOCKS - rs.shared_units
    at = first_task(bid, rs.ug0)
    seen, order = set(), []
    groups = list(late) + [(rs.router0, rs.router_tasks), (XQ0, s), (rs.route0, s)]
    for lo, n in groups:
        for b in range(lo, lo + n):
            a0 = (b - rs.ug0) % BLOCKS
            if a0 < free and a0 not in seen:
                seen.add(a0)
                order.append(a0)
    # runs of consecutive at, in priority order
    runs = []
    for a0 in order:
        if runs and runs[-1][0] + runs[-1][1] == a0:
            runs[-1][1] += 1
        else:
            runs.append([a0, 1])
    before = fx.Int32(0)
    for a0, n in runs:
        before = before + fx.min(fx.max(at - a0, fx.Int32(0)), fx.Int32(n))
    rank = at - before
    off = free - len(order)
    for a0, n in runs:
        rank = ((at >= a0) & (at < a0 + n)).select(at + (off - a0), rank)
        off += n
    return (at < free).select(rank, at)


@flyc.jit
def run_moe(c, key, bid, before_ug=None, reduce=True, router_pre=None, ug_late=()):
    """The MoE stages, in order (``before_ug``: work for this CTA once its shared
    expert's unit is done, off the routing's path; ``reduce`` False: the TP partials
    stay in the FFN region for the next launch to sum)."""
    s, tid = key.tokens, c["tid"]
    router_tasks = c["rs"].router_tasks
    route0, shared0 = c["rs"].route0, c["rs"].shared0
    shared_tasks = c["d"].shared_tasks
    ug_tasks = c["rs"].max_u * c["rs"].ug_parts
    # TMP-XQN: the norm quantizes its own rows (not under token parallel: gathered rows)
    xqn = XQN and c["own"] is None
    for t in range(first_task(bid, XQ0), 0 if xqn else s, BLOCKS):  # TMP-XQN
        await_x(c, [t])
        stamp(c, 63)  # TMP-TL
        stage_xq(c, t)
        stamp(c, 89)  # TMP-TL
        if const_expr(X8C > 1):  # TMP-X8C
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            put_x8rdy(c, t, tid)
        else:
            publish(c["put"], c["x8rdy"], t, 1, tid == 0)
    stamp(c, 19)
    multi = len(token_tiles(s)) > 1
    # reading the seam (``router_reads_seam``), the router waits for the slices alone
    dot_norm = c.get("dot_norm")
    for task in range(first_task(bid, c["rs"].router0), router_tasks, BLOCKS):
        # the gate rows in flight through x's wait
        if const_expr(router_pre is None):
            wvs = router_weights(c, task)
        else:  # TMP-RPRE
            wvs = router_pre
        if const_expr(dot_norm is None):
            await_x(c, list(range(s)))
        stage_router(c, task, wvs)
    stamp(c, 20)
    for t in range(first_task(bid, route0), s, BLOCKS):
        stage_route(c, t)
    stamp(c, 21)
    c["xl"], c["xsl"] = c["x8l"], c["x8sl"]
    # one shared unit a CTA at most: straight-line code, so LLVM does not hoist its loads
    assert c["rs"].shared_units <= BLOCKS
    unit = first_task(bid, shared0)
    if unit < c["rs"].shared_units:
        # the gate weights in flight before x's wait
        a = c["args"]
        gops = gemv_fp8_loads(
            c, a["sgu"], a["sgu_s"], HIDDEN, unit % shared_tasks, row_major=True
        )
        if const_expr(not multi):
            if const_expr(SHUP):  # TMP-SHUP
                # one token tile: the up rows' loads in flight too (ATOM's shared_unit)
                uops = gemv_fp8_loads(
                    c, a["sgu"], a["sgu_s"], HIDDEN, shared_tasks + unit, row_major=True
                )
                load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: j, s)
                stage_shared(c, unit, gops, 0, s, uops)
            else:
                load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: j, s)
                stage_shared(c, unit, gops, 0, s)
        else:
            t0 = unit // shared_tasks * TILE
            n = fx.min(fx.Int32(TILE), s - t0)
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: t0 + j, n)
            stage_shared(c, unit % shared_tasks, gops, t0, n)
    stamp(c, 22)
    if const_expr(before_ug is not None):
        before_ug()
    c["xl"], c["xsl"] = c["x8rl"], c["x8rsl"]
    if const_expr(multi):
        # past one token tile: the first round is placed, the rest come from the queue
        load_route(c, c["tab"])
        n_tiles = c["rs"].tile_first(c["tab"], c["rs"].n_union(c["tab"], s))
        ug_total = mplan.ug_tasks(n_tiles, c["rs"].ug_parts)
        task = first_task(bid, c["rs"].ug0)
        while task < ug_total:
            task = stage_ug_tile(c, task, ug_total)
    else:
        # one token tile: every task placed; shared-unit CTAs reach ug late, so take none (``ug0``)
        free = BLOCKS - c["rs"].shared_units
        if const_expr(UGP):  # TMP-UGP
            at = ug_rank(c["rs"], bid, s, ug_late)
        else:
            at = first_task(bid, c["rs"].ug0)
        if const_expr(UGD):  # TMP-UGD
            if at < free:
                load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s)
                load_route(c, c["tab"])
                stamp(c, 76)  # TMP-TL
                stage_ug2(c, at, at + free)
            else:
                load_route(c, c["tab"])
            for task in range(
                at + (1 if UGD == 3 else 2) * free,
                (at < free).select(fx.Int32(ug_tasks), at),
                free,
            ):
                stage_ug(c, task)
        else:
            loaded = fx.Int32(0)
            for task in range(at, (at < free).select(fx.Int32(ug_tasks), at), free):
                if loaded == 0:
                    # X8R first: it is ready long before the routing
                    load_x8_rows(
                        c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s
                    )
                    load_route(c, c["tab"])
                    stamp(c, 76)  # TMP-TL
                loaded = fx.Int32(1)
                if const_expr(UGW):  # TMP-UGW: the wave an SGPR (ATOM's ``cu``)
                    stage_ug(c | {"wave": uniform(c["tid"] >> 6)}, task)
                else:
                    stage_ug(c, task)
            if loaded == 0:
                # no ug task here: the down stage still reads the route table
                load_route(c, c["tab"])
        stamp_val(c, 80, lambda: c["rs"].n_union(c["tab"], s))  # TMP-TL
    stamp(c, 24)
    assert BLOCKS < DOWN_TASKS <= 2 * BLOCKS
    if const_expr(down_y(c["rs"])):
        run_down_y(c)
    else:
        # every CTA its tile; the first DOWN_TASKS - BLOCKS CTAs to arrive take the extra tiles
        down_task = first_task(bid, DOWN0)
        rank = take_down_rank(c)
        if rank < DOWN_TASKS - BLOCKS:
            stage_down(c, [down_task, BLOCKS + rank])
        else:
            stage_down(c, [down_task])
    stamp(c, 25)
    # token parallel: this rank's rows' sums alone, ``out`` from its first row
    cr = c if const_expr(c["own"] is None) else c["own_view"]
    if const_expr(reduce):
        for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
            stage_reduce(cr, task)
    stamp(c, 26)


def await_x(c, tokens):
    """Wait for the FFN seam's normed rows of ``tokens``."""
    c["poll"]([(c["xrdy"], t, 1) for t in tokens])


def moe_args(*values) -> dict:
    """The MoE stages' arguments by name, in ``ARGS`` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
