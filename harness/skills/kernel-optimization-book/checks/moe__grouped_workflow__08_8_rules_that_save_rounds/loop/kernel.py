"""FlyDSL fused MoE for DeepSeek-V4-Flash: bf16 tokens x MXFP4 experts, clamped SwiGLU.

Weights and scales are aiter's gate_up_interleaved preshuffle (16-row gate/up tiles,
16 x 64-byte fp4 blocks, shuffled e8m0 scales stored 2-D). Routes are binned per local
expert into 16-row tiles; stage 1 upconverts fp4 to bf16 with its block scale for a bf16
MFMA, clamps gate and up, applies SiLU(gate) * up and stores bf16 per route (with at most
64 routes, stage 1 gives each route its own tile and finds its local expert from
expert_mask itself, so no prep or routing kernel runs); stage 2 projects every route of a
token, weights them, and writes bf16 out. Under expert parallelism a token with one live
route splits that route's K across the waves. Masked routes stay zero.
Under expert parallelism, routes to experts off this rank and rows at or past
num_local_tokens contribute nothing.
"""

import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def _vec4(p, offset, cache=0):
    # 16-byte load at dword ``offset`` (a multiple of 4); cache 2 is non-temporal.
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((4, 268435456), (1, 4)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache), fx.Int32)
    fx.copy_atom_call(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(x)))


def _atomic_add(p, idx, value):
    return fx.Int32(llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add, (_p(p, fx.Int32) + idx).llvm_ptr,
        _raw(value), llvm.AtomicOrdering.monotonic, syncscope='agent').res)


def _local_expert(IDS, MASK, NLT, r, lane, E, G, TOP, IDS64, HAS_NLT):
    # Local expert of route r, or -1; every lane of the wave must call it (ballots).
    gid = _p(IDS, fx.Int32)[r * (2 if IDS64 else 1)]
    inside = (gid >= 0) & (gid < max(G, E))
    e = inside.select(gid, fx.Int32(-1))
    if const_expr(G > 0):
        # Bit g of word g // 64 is set when global expert g lives on this rank; the local
        # slot of gid is the number of set bits below it.
        safe = inside.select(gid, fx.Int32(0))
        q = safe >> 6
        below = fx.Int32(0)
        word = fx.Int64(0)
        for k in range_constexpr((G + 63) // 64):
            g = lane + k * 64
            held = (_p(MASK, fx.Int32)[(g < G).select(g, fx.Int32(0))] != 0) & (g < G)
            bits = fx.Int64(rocdl.ballot(T.i64, _raw(held)))
            below = below + (q > k).select(fx.Int32(fx.ctpop(bits)), fx.Int32(0))
            word = (q == k).select(bits, word)
        b = fx.Int64(safe & 63)
        below = below + fx.Int32(fx.ctpop(word & ((fx.Int64(1) << b) - 1)))
        e = (inside & (((word >> b) & 1) != 0)).select(below, fx.Int32(-1))
    if const_expr(HAS_NLT):
        token = fx.Int32(fx.Uint32(r) // fx.Uint32(TOP))
        e = (token < _p(NLT, fx.Int32)[0]).select(e, fx.Int32(-1))
    return e


def _e8m0(byte):
    return (fx.Int32(byte) << 23).bitcast(fx.Float32)


def _fp4x8(word, scale):
    # Eight fp4 (byte b: elements 2b low nibble, 2b + 1 high) times scale, as v8bf16.
    v2bf16 = ir.Type.parse("vector<2xbf16>")
    words = []
    for sel in range_constexpr(4):
        pair = rocdl.cvt_scalef32_pk_bf16_fp4(v2bf16, _raw(word), _raw(scale), sel)
        words.append(fx.Vector(pair).bitcast(fx.Int32)[0])
    return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)


def _mfma(a, b, acc):
    return fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [a, b, acc, 0, 0, 0]))


def _scales(wsrc, sc, j):
    # The dword at sb + 64 j holds the gate, up scale bytes of chunks 2 j and 2 j + 1.
    W1, WS1, wb, sb, CK, NT = wsrc
    if j not in sc:
        sc[j] = _p(WS1, fx.Int32)[sb + j * 64]


def _weights(wsrc, sc, i):
    # K chunk i of 128: gate/up blocks at dwords wb + 256 i and wb + 256 (CK + i).
    W1, WS1, wb, sb, CK, NT = wsrc
    _scales(wsrc, sc, i // 2)
    return _vec4(W1, wb + i * 256, NT), _vec4(W1, wb + (CK + i) * 256, NT)


def _acts(xsrc, i):
    # Chunk i's four 8-element A slices per 16-row block: from global (rows differ per lane) or
    # from the one X row a DIRECT CTA staged in LDS.
    kind, buf, base = xsrc
    if kind == "lds":
        return [[fx.Vector.from_elements([buf[base + i * 64 + s * 4 + q] for q in range(4)],
                                         fx.Int32).bitcast(fx.BFloat16) for s in range(4)]]
    return [[_vec4(buf, b + i * 64 + s * 4).bitcast(fx.BFloat16) for s in range(4)] for b in base]


def _k_walk(wsrc, sc, w, xsrc, n, PF, PX, accs):
    # Unrolled walk over n K chunks; w holds the weights already issued for the first PF chunks.
    # Weight loads stay PF chunks ahead of the MFMAs, X loads PX chunks ahead.
    MR = len(accs) // 2
    x = {i: _acts(xsrc, i) for i in range(min(PX, n))}
    for i in range(n):
        if i + PF < n:
            w[i + PF] = _weights(wsrc, sc, i + PF)
        if i + PX < n:
            x[i + PX] = _acts(xsrc, i + PX)
        bg, bu = w.pop(i)
        a = x.pop(i)
        word = sc[i // 2]
        sh = (i % 2) * 16
        sg = _e8m0((word >> sh) & 255)
        su = _e8m0((word >> (sh + 8)) & 255)
        gf = [_fp4x8(bg[k], sg) for k in range(4)]
        uf = [_fp4x8(bu[k], su) for k in range(4)]
        new = []
        for m in range(MR):
            ag = accs[2 * m]
            au = accs[2 * m + 1]
            for k in range(4):
                ag = _mfma(a[m][k], gf[k], ag)
                au = _mfma(a[m][k], uf[k], au)
            new.append(ag)
            new.append(au)
        accs = new
    return accs


@flyc.kernel
def _prep(MASK: fx.Pointer, C: fx.Pointer, SLOT: fx.Pointer,
          E: fx.Constexpr[int], G: fx.Constexpr[int]):
    t = fx.Int32(fx.gpu.thread_idx.x)
    scan = fx.SharedAllocator().allocate(fx.Array[fx.Int32, 512]).peek()
    if t <= E:
        _p(C, fx.Int32)[t] = fx.Int32(0)
    if const_expr(G > 0):
        # Inclusive scan of the mask gives each local expert its slot in w1.
        safe = (t < G).select(t, fx.Int32(0))
        held = (_p(MASK, fx.Int32)[safe] != 0) & (t < G)
        v = held.select(fx.Int32(1), fx.Int32(0))
        scan[t] = v
        fx.gpu.barrier()
        for s in range_constexpr(9):
            off = 1 << s
            prev = scan[(t >= off).select(t - off, fx.Int32(0))]
            fx.gpu.barrier()
            v = v + (t >= off).select(prev, fx.Int32(0))
            scan[t] = v
            fx.gpu.barrier()
        if t < G:
            _p(SLOT, fx.Int32)[t] = held.select(v - 1, fx.Int32(-1))


@flyc.kernel
def _route(IDS: fx.Pointer, SLOT: fx.Pointer, NLT: fx.Pointer, C: fx.Pointer,
           LOC: fx.Pointer, ROUTES: fx.Pointer, MAP: fx.Pointer,
           R: fx.Constexpr[int], E: fx.Constexpr[int], G: fx.Constexpr[int],
           TOP: fx.Constexpr[int], BM: fx.Constexpr[int], IDS64: fx.Constexpr[bool],
           HAS_NLT: fx.Constexpr[bool]):
    r = fx.Int32(fx.gpu.block_idx.x) * 256 + fx.Int32(fx.gpu.thread_idx.x)
    if r < R:
        # int64 ids: the low word of a non-negative id.
        gid = _p(IDS, fx.Int32)[r * (2 if IDS64 else 1)]
        inside = (gid >= 0) & (gid < max(G, E))
        safe = inside.select(gid, fx.Int32(0))
        e = safe
        if const_expr(G > 0):
            e = _p(SLOT, fx.Int32)[safe]
        e = inside.select(e, fx.Int32(-1))
        if const_expr(HAS_NLT):
            token = fx.Int32(fx.Uint32(r) // fx.Uint32(TOP))
            e = (token < _p(NLT, fx.Int32)[0]).select(e, fx.Int32(-1))
        _p(LOC, fx.Int32)[r] = e
        if e >= 0:
            slot = _atomic_add(C, e, fx.Int32(1))
            _p(ROUTES, fx.Int32)[e * R + slot] = r
            # The route taking an expert's tile-leading slot owns that tile.
            if slot % BM == 0:
                tile = _atomic_add(C, fx.Int32(E), fx.Int32(1))
                _p(MAP, fx.Int32)[tile * 2] = e
                _p(MAP, fx.Int32)[tile * 2 + 1] = slot


def _reduce_waves(red, accs, wave, lane, kw, nw, NWN, KW):
    # Sum the K-slice partials of the waves sharing this wave's N tile.
    n = len(accs)
    for i in range_constexpr(n):
        for j in range_constexpr(4):
            red[((wave * n + i) * 4 + j) * 64 + lane] = accs[i][j]
    fx.gpu.barrier()
    out = []
    for i in range_constexpr(n):
        vals = []
        for j in range_constexpr(4):
            v = fx.Float32(0.0)
            for q in range_constexpr(KW):
                v = v + red[(((q * NWN + nw) * n + i) * 4 + j) * 64 + lane]
            vals.append(v)
        out.append(vals)
    return out


@flyc.kernel
def _stage1(X: fx.Pointer, W1: fx.Pointer, WS1: fx.Pointer, C: fx.Pointer,
            MAP: fx.Pointer, ROUTES: fx.Pointer, Y: fx.Pointer, LIM: fx.Float32,
            IDS: fx.Pointer, MASK: fx.Pointer, NLT: fx.Pointer, LOC: fx.Pointer,
            D: fx.Constexpr[int], I: fx.Constexpr[int], E: fx.Constexpr[int],
            R: fx.Constexpr[int], TOP: fx.Constexpr[int], BM: fx.Constexpr[int],
            KW: fx.Constexpr[int], G: fx.Constexpr[int], IDS64: fx.Constexpr[bool],
            HAS_NLT: fx.Constexpr[bool], DIRECT: fx.Constexpr[bool], PF: fx.Constexpr[int],
            PX: fx.Constexpr[int], NT: fx.Constexpr[int]):
    # DIRECT: block row y is route y alone and writes its LOC for stage 2.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    NWN = 4 // KW
    MR = BM // 16
    CK = D // 128
    nw = wave % NWN
    kw = wave // NWN
    t16 = fx.Int32(fx.gpu.block_idx.x) * NWN + nw
    tile = fx.Int32(fx.gpu.block_idx.y)
    lds = fx.SharedAllocator()
    red = lds.allocate(fx.Array[fx.Float32, 4 * 2 * MR * 4 * 64]).peek()
    XL = DIRECT and KW == 4 and D % 2048 == 0
    xs = lds.allocate(fx.Array[fx.Int32, D // 2 if XL else 4]).peek()
    if const_expr(DIRECT):
        ex = _uniform(_local_expert(IDS, MASK, NLT, tile, lane, E, G, TOP, IDS64, HAS_NLT))
        if (fx.Int32(fx.gpu.block_idx.x) == 0) & (tid == 0):
            _p(LOC, fx.Int32)[tile] = ex
        live = ex >= 0
    else:
        live = tile < _p(C, fx.Int32)[E]
    if live:
        xrow = []
        if const_expr(DIRECT):
            e = ex
            for m in range_constexpr(MR):
                xrow.append(fx.Int32(fx.Uint32(tile) // fx.Uint32(TOP)) * D + (lane // 16) * 32)
        else:
            e = _uniform(_p(MAP, fx.Int32)[tile * 2])
            row0 = _uniform(_p(MAP, fx.Int32)[tile * 2 + 1])
            count = _uniform(_p(C, fx.Int32)[e])
            for m in range_constexpr(MR):
                sr = row0 + m * 16 + lane % 16
                sr = (sr < count).select(sr, row0)
                route = _p(ROUTES, fx.Int32)[e * R + sr]
                xrow.append(fx.Int32(fx.Uint32(route) // fx.Uint32(TOP)) * D + (lane // 16) * 32)
        # Block (t16, gate|up, c) of 16 rows x 64 bytes: lane = 16 * (k / 32 % 4) + row.
        wbase = e * (I * D // 4) + t16 * (2 * CK * 256) + lane * 4
        sbase = e * (2 * I * (D // 32)) + t16 * (D // 256 * 256) + (lane // 16) * 64 + (lane % 16) * 4
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(2 * MR)]
        n = CK // KW
        c0 = kw * n
        if const_expr(XL):
            # The X row loads go out before the weights so vmcnt retires them first. Thread t
            # stages dwords [XQ t, XQ t + XQ) of the row, which lie in its own wave's K slice.
            XQ = D // 512
            xt = fx.Int32(fx.Uint32(tile) // fx.Uint32(TOP)) * (D // 2) + tid * XQ
            xv = [_vec4(X, xt + 4 * j) for j in range_constexpr(XQ // 4)]
        wsrc = (W1, WS1, wbase + c0 * 256, (sbase >> 2) + c0 * 32, CK, NT)
        # Issue order X row, scales, weights: vmcnt retires in order, so chunk 0 waits only on
        # its own weights. The barriers stop the scheduler regrouping or sinking these loads.
        rocdl.sched_barrier(0)
        sc = {}
        if const_expr(PF >= n):
            for j in range_constexpr(n // 2):
                _scales(wsrc, sc, j)
            rocdl.sched_barrier(0)
        w = {i: _weights(wsrc, sc, i) for i in range_constexpr(min(PF, n))}
        rocdl.sched_barrier(0)
        if const_expr(XL):
            for j in range_constexpr(XQ // 4):
                for q in range_constexpr(4):
                    xs[tid * XQ + 4 * j + q] = xv[j][q]
            xsrc = ("lds", xs, c0 * 64 + (lane // 16) * 16)
        else:
            xsrc = ("glb", X, [(xrow[m] >> 1) + c0 * 64 for m in range_constexpr(MR)])
        accs = _k_walk(wsrc, sc, w, xsrc, n, PF, 0 if XL else PX, accs)
        if const_expr(KW > 1):
            sums = _reduce_waves(red, accs, wave, lane, kw, nw, NWN, KW)
        else:
            sums = [[accs[i][j] for j in range_constexpr(4)] for i in range_constexpr(2 * MR)]
        if kw == 0:
            neg = fx.Float32(0.0) - LIM
            for m in range_constexpr(MR):
                for j in range_constexpr(4):
                    g = sums[2 * m][j]
                    u = sums[2 * m + 1][j]
                    g = (g > LIM).select(LIM, g)
                    u = (u > LIM).select(LIM, u)
                    u = (u < neg).select(neg, u)
                    ep = fx.Float32(rocdl.exp2(T.f32, _raw(g * fx.Float32(-1.4426950408889634))))
                    sig = fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + ep)))
                    y = fx.BFloat16(g * sig * u)
                    if const_expr(DIRECT):
                        if const_expr(m == 0 and j == 0):
                            if lane < 16:
                                _p(Y, fx.BFloat16)[tile * I + t16 * 16 + lane] = y
                    else:
                        sr = row0 + m * 16 + (lane // 16) * 4 + j
                        if sr < count:
                            route = _p(ROUTES, fx.Int32)[e * R + sr]
                            _p(Y, fx.BFloat16)[route * I + t16 * 16 + lane % 16] = y


def _split_chunks(wave, CK, TOP):
    # K chunks of one route dealt to TOP waves: waves below REM take BASE + 1, the rest
    # BASE. A short wave's extra step reloads its first chunk and is not summed.
    BASE = CK // TOP
    REM = CK % TOP
    start = wave * BASE + (wave < REM).select(wave, fx.Int32(REM))
    n = BASE + (1 if REM else 0)
    cs = [start + i for i in range(n)]
    keeps = [None] * n
    if REM:
        cs[n - 1] = (wave < REM).select(cs[n - 1], start)
        keeps[n - 1] = wave < REM
    return cs, keeps


def _w2_walk(Y, W2, WS2, ybase, e, cs, keeps, lane, nbase, CK, I, D, tiles):
    # Row 0 of each 16x16 tile is this route; lanes 0-15 hold its columns in element 0.
    # K chunks cs (Python or traced ints; None is all CK) go in blocks of 4: a block's Y,
    # weight and scale loads all issue before its first MFMA. A chunk whose keep is false
    # is not summed. The scale bytes of an even c and the next odd c share one aligned
    # dword; the tile parity picks the byte within the pair.
    if cs is None:
        cs = list(range(CK))
        keeps = [None] * CK
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]
    wb = []
    s4 = []
    shl = []
    for b in range_constexpr(tiles):
        n16 = nbase + b
        wb.append(e * (D * I // 8) + n16 * (CK * 256) + lane * 4)
        s4.append((e * (D * (I // 32)) + (n16 // 2) * (I // 256 * 256)
                   + (lane // 16) * 64 + (lane % 16) * 4) >> 2)
        shl.append((n16 % 2) * 8)
    for blk in range_constexpr(0, len(cs), 4):
        loaded = []
        sdw = {}
        for c in cs[blk:blk + 4]:
            af = [_vec4(Y, (ybase + c * 128 + s * 8) // 2).bitcast(fx.BFloat16)
                  for s in range_constexpr(4)]
            bws = []
            sws = []
            for b in range_constexpr(tiles):
                bws.append(_vec4(W2, wb[b] + c * 256))
                if isinstance(c, int):
                    if (b, c // 2) not in sdw:
                        sdw[(b, c // 2)] = _p(WS2, fx.Int32)[s4[b] + (c // 2) * 64]
                    sws.append(sdw[(b, c // 2)])
                else:
                    sws.append(_p(WS2, fx.Int32)[s4[b] + (c // 2) * 64])
            loaded.append((c, af, bws, sws))
        for (c, af, bws, sws), keep in zip(loaded, keeps[blk:blk + 4]):
            for b in range_constexpr(tiles):
                sw = _e8m0((sws[b] >> (shl[b] + (c % 2) * 16)) & 255)
                acc = accs[b]
                for s in range_constexpr(4):
                    acc = _mfma(af[s], _fp4x8(bws[b][s], sw), acc)
                if keep is None:
                    accs[b] = acc
                else:
                    accs[b] = fx.Vector.from_elements(
                        [keep.select(acc[j], accs[b][j]) for j in range_constexpr(4)], fx.Float32)
    return accs


# One CTA, BN columns of one token, one wave per route. This is the TP path (I is 256
# or 512): every route is live and K is short, so each wave walks its own route's K.
# UNROLL picks the unrolled walk over the runtime loop.
@flyc.kernel
def _stage2_tp(Y: fx.Pointer, W2: fx.Pointer, WS2: fx.Pointer, LOC: fx.Pointer,
               RW: fx.Pointer, OUT: fx.Pointer,
               D: fx.Constexpr[int], I: fx.Constexpr[int], TOP: fx.Constexpr[int],
               BN: fx.Constexpr[int], UNROLL: fx.Constexpr[bool]):
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    token = fx.Int32(fx.gpu.block_idx.y)
    nbase = fx.Int32(fx.gpu.block_idx.x) * (BN // 16)
    tiles = BN // 16
    CK = I // 128
    partials = fx.SharedAllocator().allocate(fx.Array[fx.Float32, TOP * BN]).peek()
    route = token * TOP + wave
    e = _uniform(_p(LOC, fx.Int32)[route])
    # Zero first. A masked wave leaves that zero. An active wave overwrites it
    # from inside the branch, because a value assigned there does not escape.
    if lane < 16:
        for b in range_constexpr(tiles):
            partials[wave * BN + b * 16 + lane] = fx.Float32(0.0)
    if e >= 0:
        ybase = route * I + (lane // 16) * 32
        if const_expr(UNROLL):
            accs = _w2_walk(Y, W2, WS2, ybase, e, None, None, lane, nbase, CK, I, D, tiles)
        else:
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]
            for c in range(CK):
                af = [_vec4(Y, (ybase + c * 128 + s * 8) // 2).bitcast(fx.BFloat16)
                      for s in range_constexpr(4)]
                new = []
                for b in range_constexpr(tiles):
                    n16 = nbase + b
                    wbase = e * (D * I // 8) + n16 * (CK * 256) + lane * 4
                    sbase = (e * (D * (I // 32)) + (n16 // 2) * (I // 256 * 256)
                             + (lane // 16) * 64 + (lane % 16) * 4 + n16 % 2)
                    bw = _vec4(W2, wbase + c * 256)
                    sw = _e8m0(_p(WS2, fx.Uint8)[sbase + (c // 2) * 256 + (c % 2) * 2])
                    bf = [_fp4x8(bw[s], sw) for s in range_constexpr(4)]
                    acc = accs[b]
                    for s in range_constexpr(4):
                        acc = _mfma(af[s], bf[s], acc)
                    new.append(acc)
                accs = new
        if lane < 16:
            for b in range_constexpr(tiles):
                partials[wave * BN + b * 16 + lane] = accs[b][0]
    fx.gpu.barrier()
    if tid < BN:
        total = fx.Float32(0.0)
        col0 = fx.Int32(fx.gpu.block_idx.x) * BN
        for j in range_constexpr(TOP):
            r = token * TOP + j
            v = partials[j * BN + tid] * _p(RW, fx.Float32)[r]
            total = total + (_p(LOC, fx.Int32)[r] >= 0).select(v, fx.Float32(0.0))
        _p(OUT, fx.BFloat16)[token * D + col0 + tid] = fx.BFloat16(total)


# Same CTA shape, under expert parallelism. Each live wave walks its own route's K and
# leaves its weighted partial in LDS. A token with exactly one live route deals that
# route's K chunks to every wave instead, so one wave does not walk all of K while the
# rest idle. A masked route is never written and stays zero.
@flyc.kernel
def _stage2_ep(Y: fx.Pointer, W2: fx.Pointer, WS2: fx.Pointer, LOC: fx.Pointer,
               RW: fx.Pointer, OUT: fx.Pointer,
               D: fx.Constexpr[int], I: fx.Constexpr[int], TOP: fx.Constexpr[int],
               BN: fx.Constexpr[int]):
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    token = fx.Int32(fx.gpu.block_idx.y)
    nbase = fx.Int32(fx.gpu.block_idx.x) * (BN // 16)
    tiles = BN // 16
    CK = I // 128
    partials = fx.SharedAllocator().allocate(fx.Array[fx.Float32, TOP * BN]).peek()
    nlive = fx.Int32(0)
    only = fx.Int32(0)
    for j in range_constexpr(TOP):
        live = _uniform(_p(LOC, fx.Int32)[token * TOP + j]) >= 0
        nlive = nlive + live.select(fx.Int32(1), fx.Int32(0))
        only = live.select(fx.Int32(j), only)
    nlive = _uniform(nlive)
    only = _uniform(only)
    route = token * TOP + wave
    e = _uniform(_p(LOC, fx.Int32)[route])
    if lane < 16:
        for b in range_constexpr(tiles):
            partials[wave * BN + b * 16 + lane] = fx.Float32(0.0)
    if nlive == 1:
        cs, keeps = _split_chunks(wave, CK, TOP)
        r1 = token * TOP + only
        e1 = _uniform(_p(LOC, fx.Int32)[r1])
        accs = _w2_walk(Y, W2, WS2, r1 * I + (lane // 16) * 32, e1, cs, keeps, lane, nbase,
                        CK, I, D, tiles)
        w1 = _p(RW, fx.Float32)[r1]
        if lane < 16:
            for b in range_constexpr(tiles):
                partials[wave * BN + b * 16 + lane] = accs[b][0] * w1
    else:
        if e >= 0:
            accs = _w2_walk(Y, W2, WS2, route * I + (lane // 16) * 32, e, None, None, lane,
                            nbase, CK, I, D, tiles)
            w = _p(RW, fx.Float32)[route]
            if lane < 16:
                for b in range_constexpr(tiles):
                    partials[wave * BN + b * 16 + lane] = accs[b][0] * w
    fx.gpu.barrier()
    if tid < BN:
        total = fx.Float32(0.0)
        col0 = fx.Int32(fx.gpu.block_idx.x) * BN
        for j in range_constexpr(TOP):
            total = total + partials[j * BN + tid]
        _p(OUT, fx.BFloat16)[token * D + col0 + tid] = fx.BFloat16(total)


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr(), assumed_align=16)


@functools.cache
def _build(x_shape, ids_shape, w1_shape, ids_dtype, rw_dtype, device, G, HAS_NLT):
    M, D = x_shape
    TOP = ids_shape[1]
    E = w1_shape[0]
    I = w1_shape[1] // 2
    R = M * TOP
    assert rw_dtype == torch.float32, "topk_weights must be float32"
    assert ids_dtype in (torch.int32, torch.int64)
    assert D % 256 == 0 and I % 256 == 0 and E + 1 <= 512 and G <= 512
    IDS64 = ids_dtype == torch.int64
    BM = 16
    # Few routes: one stage-1 tile per route, local expert found in stage 1, no _prep/_route.
    DIRECT = R <= 64
    KW1 = 4 if DIRECT else 1
    # Stage-1 weight loads run PF1 K chunks ahead (all of a wave's chunks on the small path).
    PF1 = D // 128 // KW1 if DIRECT else 4
    assert D // 128 // KW1 % 2 == 0, "a wave's K slice starts on an even chunk (scale dword pairs)"
    PX1 = 1
    # Non-temporal weight loads under expert parallelism, where routes rarely share an expert;
    # under TP, routes that share one reuse its weights from L2.
    NT1 = 2 if G > 0 else 0
    max_tiles = (R + (BM - 1) * min(R, E) + BM - 1) // BM

    BN = 16
    assert D % BN == 0
    # The unrolled TP stage-2 walk measured slower than the runtime loop at 4 tokens x 4 K
    # chunks (inter 512) and faster below that.
    UNROLL2 = False  # check arm: TP stage-2 walk always a runtime loop
    sizes = (
        (E + 1, torch.int32), (max(G, 1), torch.int32), (R, torch.int32), (E * R, torch.int32),
        (max_tiles * 2, torch.int32), (R * I, torch.bfloat16),
    )
    ws = tuple(torch.empty((n,), dtype=dtype, device=device) for n, dtype in sizes)

    @flyc.jit
    def dispatch(X: fx.Pointer, W1: fx.Pointer, W2: fx.Pointer, RW: fx.Pointer,
                 IDS: fx.Pointer, WS1: fx.Pointer, WS2: fx.Pointer, MASK: fx.Pointer,
                 NLT: fx.Pointer, C: fx.Pointer, SLOT: fx.Pointer, LOC: fx.Pointer,
                 ROUTES: fx.Pointer, MAP: fx.Pointer, Y: fx.Pointer,
                 OUT: fx.Pointer, LIM: fx.Float32, execute: fx.Int32, stream: fx.Stream):
        if execute != 0:
            if const_expr(not DIRECT):
                _prep(MASK, C, SLOT, E, G).launch(grid=(1,), block=(512,), stream=stream)
                _route(IDS, SLOT, NLT, C, LOC, ROUTES, MAP, R, E, G, TOP, BM, IDS64, HAS_NLT).launch(
                    grid=((R + 255) // 256,), block=(256,), stream=stream)
            _stage1(X, W1, WS1, C, MAP, ROUTES, Y, LIM, IDS, MASK, NLT, LOC, D, I, E, R, TOP, BM,
                    KW1, G, IDS64, HAS_NLT, DIRECT, PF1, PX1, NT1).launch(
                grid=(I // 16 // (4 // KW1), R if DIRECT else max_tiles), block=(256,),
                stream=stream)
            if const_expr(G > 0):
                _stage2_ep(Y, W2, WS2, LOC, RW, OUT, D, I, TOP, BN).launch(
                    grid=(D // BN, M), block=(TOP * 64,), stream=stream)
            else:
                _stage2_tp(Y, W2, WS2, LOC, RW, OUT, D, I, TOP, BN, UNROLL2).launch(
                    grid=(D // BN, M), block=(TOP * 64,), stream=stream)

    null = flyc.from_c_void_p(fx.Uint8, 0, assumed_align=16)
    compiled = flyc.compile(dispatch, *([null] * 16), 10.0, 0, fx.Stream(None))

    def launch(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale,
               expert_mask, num_local_tokens, swiglu_limit, out):
        inputs = (hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale)
        mask = _ptr(expert_mask) if G > 0 else null
        nlt = _ptr(num_local_tokens) if HAS_NLT else null
        limit = 3.0e38 if swiglu_limit is None else swiglu_limit
        compiled(*(_ptr(t) for t in inputs), mask, nlt, *(_ptr(t) for t in ws), _ptr(out),
                 limit, 1, fx.Stream(torch.cuda.current_stream()))

    return launch


def run(*, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, activation,
        quant_type, doweight_stage1, gate_mode, act_quant, expert_mask, beta, linear_beta,
        swiglu_limit, out_dtype, out):
    """Fused MoE into ``out``; serves silu, interleaved gate/up, stage-2 routing weights."""
    global_experts = 0 if expert_mask is None else expert_mask.shape[0]
    launch = _build(hidden_states.shape, topk_ids.shape, w1.shape, topk_ids.dtype,
                    topk_weights.dtype, hidden_states.device, global_experts, False)
    launch(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale,
           expert_mask, None, swiglu_limit, out)
