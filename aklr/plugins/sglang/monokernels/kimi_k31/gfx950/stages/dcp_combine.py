# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's, not sgl-amd-mono's (VENDORED.md): the decode context parallel reduce of a DSA layer as one launch.

Every DCP rank holds the attention partials of all heads over its own KV shard, ``v`` [m, H, 128] bf16 with
their LSE [m, H] f32, and owns H / TP heads of the result. SGLang's a2a reduce packs the partials, exchanges
them in one NCCL all-to-all and combines each rank's heads by LSE weight: three launches a layer (27 us at 10
rows, of which the all-to-all is 18). Its one-kernel form (``sglang.kernels.ops.attention.dcp_push_combine``
over CustomAllReduceV2's push plane) is NVIDIA's; this is that kernel on ``coll``'s tagged hand-off.

A reduce-scatter of ``coll`` with a weight: every rank puts the partials of the heads rank j owns, and their
LSE, into rank j's region next to the launch tag; the owner polls the TP partials of each unit (4 elements)
and the TP LSE of its head, and stores ``sum_r w_r v_r / max(sum_r w_r, 1)``, ``w_r = exp(lse_r - max lse)``,
a NaN or +inf LSE (a shard with no key for the head) taken as -inf, in f32 in rank order: SGLang's
``dcp_lse_combine_triton`` on what its all-to-all delivers.

The layout is the widest step's (``mmax`` rows) and the row count a run-time argument, so one build serves
every batch size; the regions are double-buffered by the launch parity as ``coll``'s are.

``project``: the launch also makes the partials it puts. SGLang's project-before-merge runs a bmm before the
reduce (every head's 512 latent values times its 128 value rows, ``_dcp_project_partials``) whose result is
only put to the heads' owners; here a CTA holds up to 96 rows of one head's latent partials in LDS, each of its
eight waves multiplies them by 16 of the head's value rows (weights [heads, 128, 512], a value's 512 contiguous)
and a lane puts its 4 values to the owner as it would have put the loaded ones.

``gated``: the owner multiplies its result by the layer's output gate before the store, as SGLang's
``kimi_k3_mla_output_gate`` does on the reduce's output (the launch after it in a Kimi-K3.1 DSA layer):
``bf16(bf16(reduced) * bf16(sigmoid(gate)))``, ``gate`` [m, heads / TP * 128] bf16 dense.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from aklr.plugins.sglang.monokernels.common import guard
from aklr.plugins.sglang.monokernels.common.epoch import epoch_begin, epoch_end
from aklr.plugins.sglang.monokernels.common.kept import kept
from aklr.plugins.sglang.monokernels.common.ops import (
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_exp,
    hw_exp2,
    hw_rcp,
    ld_i32,
    load_ptr64,
    mfma_bf16,
    rsrc,
    uniform,
)
from aklr.plugins.sglang.monokernels.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from aklr.plugins.sglang.monokernels.kimi_k31.gfx950.stages import coll

SOURCES = kernel_sources(__name__)

TP = coll.TP
HEAD_DIM = 128
_NEG_INF = float("-inf")
_POS_INF = float("inf")
_LOG2E = 1.4426950408889634
LATENT = 512  # the latent width ``project`` multiplies by the value rows
CHUNK = 96  # rows of a head's latent partials a CTA holds in LDS (98,304 B)


def layout(mmax, heads):
    """Byte offsets of one parity half, {"rs", "ls"}, and the half's size: the tagged partials
    [source][row][heads / TP * 128] (4 B and its tag an element pair) and the tagged LSE
    [source][row][heads / TP]."""
    hpr = heads // TP
    rs = TP * mmax * hpr * HEAD_DIM * 4
    ls = TP * mmax * hpr * 8
    half = (rs + ls + 255) // 256 * 256
    return {"rs": 0, "ls": rs}, half


def peer_bytes(mmax, heads):
    """The peer buffer of the reduce: two halves and the guard's flags."""
    return 2 * layout(mmax, heads)[1] + guard.FLAG_BYTES


def _lse(word):
    """An LSE word as f32, a NaN or +inf (no key on the shard) as -inf."""
    x = fx.Int32(word).bitcast(fx.Float32)
    return ((x != x) | (x == fx.Float32(_POS_INF))).select(fx.Float32(_NEG_INF), x)


_BUILDS: dict = {}


def standalone(mmax, heads, launches, base_e=True, advance=False, gated=False, project=False):
    """The launch for steps of up to ``mmax`` rows, ``launches`` of it a step (slot 0 ..): ``v`` and ``lse``
    by their byte strides a row and a head, ``out`` [m, heads / TP * 128] bf16 dense. ``advance``: the launch
    moves the epoch on itself (``common/epoch``: every CTA marks the epoch it read, CTA 0 bumps it once all
    have), for a caller with no step to bump it in: ``launches`` 1, slot 0, an epoch buffer of
    ``guard.GUARD_WORDS + BLOCKS`` words. ``gated``: ``out`` is the result times the sigmoid of ``gate`` (the
    launch's ``gate``, as dense as ``out``; unread otherwise). ``project``: ``v`` is the latent partials
    [m, heads, 512] (its strides) and ``wv`` the value rows [heads, 128, 512] bf16 dense (unread otherwise)."""
    keyed = key_tuple(locals(), SOURCES)
    key = (mmax, heads, launches, base_e, advance, gated, project)
    assert not advance or launches == 1
    if key in _BUILDS:
        return _BUILDS[key]
    assert heads % TP == 0
    hpr = heads // TP
    sl = hpr * HEAD_DIM
    q4 = sl // 4
    offs, half = layout(mmax, heads)
    fo = 2 * half
    grp = BLOCKS // TP
    assert not project or (WAVES * 16 == HEAD_DIM and LATENT % 32 == 0)
    quads = CHUNK * LATENT // 8  # 16 B loads of a chunk

    @fx.struct
    class Smem:
        rows: fx.Array[fx.Int32, CHUNK * LATENT // 2, 16]

    name = (
        f"k31_dcp_combine_m{mmax}_h{heads}_l{launches}_e{int(base_e)}_a{int(advance)}_g{int(gated)}"
        f"_p{int(project)}"
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def combine_kernel(
        v: Int64,
        lse: Int64,
        out: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot: Int32,
        m: Int32,
        v_row: Int32,
        v_head: Int32,
        lse_row: Int32,
        lse_head: Int32,
        gate: Int64,
        wv: Int64,
    ):
        own = load_ptr64(peers, rank)
        with guard.scope(guard.Guard(epoch, own=own, peers=peers, rank=rank, npes=TP, flags_offset=fo)):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            c = coll.region_context(peers, rank, epoch, slot, offs, half, tid, bid, launches, "launch")
            if const_expr(advance):
                # after the context has read the epoch for its tag and parity: CTA 0 moves it on only once
                # every CTA has marked this one
                ep = uniform(ld_i32(epoch, 0))
                epoch_begin(c, epoch, ep)
            # CTA group j (BLOCKS / TP CTAs) puts to rank j, so a wave's destination is uniform
            j = bid // grp
            gw = (bid % grp) * THREADS + tid
            dst_rs, dst_ls = c["rs_of"](j), c["ls_of"](j)
            r_v = rsrc(v)
            if const_expr(project):
                lds = fx.SharedAllocator().allocate(Smem).peek().rows.ptr
                lane, wave = tid % 64, tid // 64
                r_wv = rsrc(wv)
                # a task: one of rank j's heads, CHUNK of its rows; a CTA of the group every grp-th task
                for ptask in range(bid % grp, hpr * ((mmax + CHUNK - 1) // CHUNK), grp):
                    phl, prow0 = ptask % hpr, (ptask // hpr) * CHUNK
                    if fx.Int32(prow0) < m:
                        ph = j * hpr + phl
                        # the head's latent rows prow0 .. into LDS, a lane 8 values (a row past m: the last's)
                        for pi in range_constexpr(quads // THREADS):
                            pe = tid + THREADS * pi
                            plr = fx.min(fx.Int32(prow0 + pe // (LATENT // 8)), m - 1)
                            pat = plr * v_row + ph * v_head + (pe % (LATENT // 8)) * 16
                            pquad = fx.Vector(bo.buffer_load(r_v, pat // 4, vec_width=4, dtype=T.i32))
                            fx.ptr_store(pquad, lds + pe * 4)
                        gpu.barrier()
                        # this wave's 16 value rows of the head over the latent: 16 units of 32 (issued after
                        # the rows: ahead of them, and with only the needed rounds loaded, both measured slower)
                        pvrow = (ph * HEAD_DIM + wave * 16 + lane % 16) * LATENT + (lane // 16) * 8
                        pops = [
                            fx.Vector(bo.buffer_load(r_wv, (pvrow + 32 * pu) // 2, vec_width=4, dtype=T.i32))
                            for pu in range_constexpr(LATENT // 32)
                        ]
                        for pt in range_constexpr(CHUNK // 16):
                            if fx.Int32(prow0 + 16 * pt) < m:
                                pacc = fx.Vector.filled(4, 0.0, fx.Float32)
                                for pu in range_constexpr(LATENT // 32):
                                    px = fx.ptr_load(
                                        lds
                                        + ((pt * 16 + lane % 16) * LATENT + 32 * pu + (lane // 16) * 8) // 2,
                                        result_type=fx.Vector.make_type(4, fx.Int32),
                                    )
                                    pacc = mfma_bf16(
                                        pops[pu].bitcast(fx.BFloat16), fx.Vector(px).bitcast(fx.BFloat16), pacc
                                    )
                                # a lane: row prow0 + 16 pt + lane % 16, 4 of the head's values from 16 wave on
                                prow = prow0 + 16 * pt + lane % 16
                                pcol = phl * HEAD_DIM + wave * 16 + 4 * (lane // 16)
                                if fx.Int32(prow) < m:
                                    c["put_words"](
                                        dst_rs,
                                        (rank * mmax * sl + prow * sl + pcol) // 2,
                                        [
                                            bf16_pair(pacc[0], pacc[1]).bitcast(fx.Int32),
                                            bf16_pair(pacc[2], pacc[3]).bitcast(fx.Int32),
                                        ],
                                    )
                        gpu.barrier()
            else:
                for it in range(gw, mmax * q4, grp * THREADS):
                    row, q = it // q4, it % q4
                    if fx.Int32(row) < m:
                        head = j * hpr + (4 * q) // HEAD_DIM
                        at = row * v_row + head * v_head + ((4 * q) % HEAD_DIM) * 2
                        w = fx.Vector(bo.buffer_load(r_v, at // 4, vec_width=2, dtype=T.i32))
                        c["put_words"](dst_rs, (rank * mmax * sl + row * sl + 4 * q) // 2, [w[0], w[1]])
            for it in range(gw, mmax * hpr, grp * THREADS):
                row, hl = it // hpr, it % hpr
                if fx.Int32(row) < m:
                    at = row * lse_row + (j * hpr + hl) * lse_head
                    c["put_words"](dst_ls, rank * mmax * hpr + row * hpr + hl, [ld_i32(lse, at // 4)])
            # the owner: each unit's TP partials and its head's TP LSE, in rank order
            r_out = rsrc(out)
            r_gate = rsrc(gate)
            for it in range(bid * THREADS + tid, mmax * q4, BLOCKS * THREADS):
                row, q = it // q4, it % q4
                if fx.Int32(row) < m:
                    hl = (4 * q) // HEAD_DIM
                    got_l = c["poll"](
                        [(c["ls_own"], src * mmax * hpr + row * hpr + hl, 1) for src in range(TP)]
                    )
                    got_v = c["poll"](
                        [(c["rs_own"], (src * mmax * sl + row * sl + 4 * q) // 2, 2) for src in range(TP)]
                    )
                    ls = [_lse(got_l[src][0]) for src in range_constexpr(TP)]
                    top = ls[0]
                    for src in range_constexpr(1, TP):
                        top = fx.max(top, ls[src])
                    top = (top == fx.Float32(_NEG_INF)).select(fx.Float32(0.0), top)
                    acc = [fx.Float32(0.0)] * 4
                    total = fx.Float32(0.0)
                    for src in range_constexpr(TP):
                        if const_expr(base_e):
                            weight = hw_exp(ls[src] - top)
                        else:
                            weight = hw_exp2(ls[src] - top)
                        total = total + weight
                        vals = [x for word in got_v[src] for x in bf2_f32(word)]
                        acc = [a + x * weight for a, x in zip(acc, vals)]
                    inv = hw_rcp(fx.max(total, fx.Float32(1.0)))
                    vals = [a * inv for a in acc]
                    if const_expr(gated):
                        # SGLang's output gate on the reduce's bf16 result, the sigmoid rounded to bf16 first
                        pair = fx.Vector(
                            bo.buffer_load(r_gate, (row * sl + 4 * q) // 2, vec_width=2, dtype=T.i32)
                        )
                        logits = [x for word in (pair[0], pair[1]) for x in bf2_f32(fx.Int32(word))]
                        vals = [
                            bf16_round(x)
                            * bf16_round(fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(g * -_LOG2E)))
                            for x, g in zip(vals, logits)
                        ]
                    words = [
                        bf16_pair(vals[0], vals[1]).bitcast(fx.Int32),
                        bf16_pair(vals[2], vals[3]).bitcast(fx.Int32),
                    ]
                    bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), r_out, (row * sl + 4 * q) // 2)
            if const_expr(advance):
                epoch_end(c, epoch, ep)

    @flyc.jit
    def launch(
        v: Int64,
        lse: Int64,
        out: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot: Int32,
        m: Int32,
        v_row: Int32,
        v_head: Int32,
        lse_row: Int32,
        lse_head: Int32,
        gate: Int64,
        wv: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):  # noqa: B008
        _ = keyed
        combine_kernel(
            v, lse, out, peers, rank, epoch, slot, m, v_row, v_head, lse_row, lse_head, gate, wv
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    launch = kept(launch)
    _BUILDS[key] = launch
    return launch
