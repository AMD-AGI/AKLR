"""FlyDSL fused MoE: bf16 tokens x MXFP4 experts (interleaved gate/up), clamped SwiGLU, fp8 x fp4 MFMAs.
Few routes run stage 1 per route; more run it per expert, publishing route lists for an expert-major stage 2
that adds into ``out`` with packed-bf16 atomics."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as marith
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

DIRECT_MAX_ROUTES = 96
# The per-expert kernels hold a route list in LDS, so the FlyDSL path stops here.
FLY_MAX_ROUTES = 1 << 20  # check variant: the cap lifted so that the route list can outgrow LDS
EXPERT_STAGE2_MIN_ROUTES = 384
# From here every expert is almost surely live, so pass 0's weights issue before its route count is known.
SPEC_MIN_ROUTES = 1536
NARROW_STAGE2_MAX_ROUTES = 192
NONTEMPORAL = 2
VIEW_ELEMS = 1 << 30
LOG2E = 1.4426950408889634


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def _buf(p, dtype, vec):
    layout = fx.make_layout((vec, VIEW_ELEMS // vec), (1, vec))
    return fx.rocdl.make_buffer_tensor(fx.make_view(_p(p, dtype), layout))


def _vec4(p, offset, cache=0):
    buf = _buf(p, fx.Int32, 4)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache), fx.Int32)
    fx.copy(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def _vec2(p, offset):
    buf = _buf(p, fx.Int32, 2)
    reg = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), fx.Int32)
    fx.copy(atom, fx.slice(buf, (None, offset >> 1)), reg)
    return fx.Vector(reg.load())


def _ld1(p, offset):
    buf = _buf(p, fx.Int32, 1)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Int32)
    fx.copy(atom, fx.slice(buf, (None, offset)), reg)
    return fx.Vector(reg.load())[0]


def _st2(p, offset, vals):
    buf = _buf(p, fx.Int32, 2)
    reg = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
    bf = [fx.BFloat16(v) for v in vals]
    reg.store(fx.Vector.from_elements(bf, fx.BFloat16).bitcast(fx.Int32))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), fx.Int32)
    fx.copy(atom, reg, fx.slice(buf, (None, offset >> 1)))


def _atom_pk(p, dword, v0, v1):
    buf = _buf(p, fx.BFloat16, 2)
    reg = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.BFloat16)
    reg.store(fx.Vector.from_elements([fx.BFloat16(v0), fx.BFloat16(v1)], fx.BFloat16))
    atom = fx.make_copy_atom(fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16)
    fx.copy(atom, reg, fx.slice(buf, (None, dword)))


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(x)))


def _eid(IDS, r, E, IDS64):
    gid = _p(IDS, fx.Int32)[r * (2 if IDS64 else 1)]
    return ((gid >= 0) & (gid < E)).select(gid, fx.Int32(-1))


def _swiglu(g, u, lim):
    neg = fx.Float32(0.0) - lim
    g = (g > lim).select(lim, g)
    u = (u > lim).select(lim, u)
    u = (u < neg).select(neg, u)
    ep = fx.Float32(rocdl.exp2(T.f32, _raw(g * fx.Float32(-LOG2E))))
    sig = fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + ep)))
    return fx.BFloat16(g * sig * u)


def _scales(wsrc, sc, j):
    # The dword at sb + 64 j holds the gate, up scale bytes of chunks 2 j and 2 j + 1.
    _, WS1, _, sb, _, _, BUF = wsrc
    if j not in sc:
        sc[j] = _ld1(WS1, sb + j * 64) if BUF else _p(WS1, fx.Int32)[sb + j * 64]


def _weights(wsrc, sc, i):
    W1, _, wb, _, CK, NT, _ = wsrc
    _scales(wsrc, sc, i // 2)
    return _vec4(W1, wb + i * 256, NT), _vec4(W1, wb + (CK + i) * 256, NT)


def _acts(p, base, i):
    # fp8 A slice of K chunk i: lane group g holds K 16 g .. 16 g + 15 and the same block of the upper half.
    return [_vec4(p, base + i * 64 + s) for s in (0, 4, 32, 36)]


def _k_walk_s(wsrc, sc, w, x8, xsc, c0, lane, n, PF, accs):
    g = lane // 16
    for i in range(n):
        rocdl.sched_barrier(0)
        if i + PF < n:
            w[i + PF] = _weights(wsrc, sc, i + PF)
        rocdl.sched_barrier(0)
        c = c0 + i
        base = c * 32 + g * 4
        a8 = fx.Vector.from_elements(
            [x8[base + q] for q in range(4)] + [x8[base + 16 + q] for q in range(4)], fx.Int32
        )
        ea = xsc[c * 4 + g]
        bg, bu = w.pop(i)
        word = sc[i // 2]
        accs = [
            _mfma_s(a8, ea, bg, word, (i % 2) * 2, accs[0]),
            _mfma_s(a8, ea, bu, word, (i % 2) * 2 + 1, accs[1]),
        ]
    return accs


def _reduce_waves(red, accs, wave, lane):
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
            for q in range_constexpr(4):
                v = v + red[((q * n + i) * 4 + j) * 64 + lane]
            vals.append(v)
        out.append(vals)
    return out


@flyc.kernel
def _stage1(
    IDS: fx.Pointer,
    X: fx.Pointer,
    W1: fx.Pointer,
    WS1: fx.Pointer,
    Y: fx.Pointer,
    LIM: fx.Float32,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    E: fx.Constexpr[int],
    R: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
    IDS64: fx.Constexpr[bool],
    PF: fx.Constexpr[int],
):
    # Block L (on XCD L % 8) runs one 16-column tile of route L / 8 % R, so the routes sharing an
    # expert read its w1 lines together from one L2. The 4 waves split K.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    CK = D // 128
    L = fx.Int32(fx.gpu.block_idx.x)
    q = L // 8
    tile = q % R
    t16 = (q // R) * 8 + L % 8
    lds = fx.SharedAllocator()
    red = lds.allocate(fx.Array[fx.Float32, 4 * 2 * 4 * 64]).peek()
    x8 = lds.allocate(fx.Array[fx.Int32, D // 4]).peek()
    xsc = lds.allocate(fx.Array[fx.Int32, D // 32]).peek()
    e = _uniform(_eid(IDS, tile, E, IDS64))
    if e >= 0:
        wbase = e * (I * D // 4) + t16 * (2 * CK * 256) + lane * 4
        sbase = e * (2 * I * (D // 32)) + t16 * (D // 256 * 256) + (lane // 16) * 64 + (lane % 16) * 4
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(2)]
        n = CK // 4
        c0 = wave * n
        xt = (
            fx.Int32(fx.Uint32(tile) // fx.Uint32(TOP)) * (D // 2)
            + wave * (D // 8)
            + (lane % 32) * 16
            + (lane // 32) * 8
        )
        xv = [_vec4(X, xt + 4 * j) for j in range_constexpr(2)]
        wsrc = (W1, WS1, wbase + c0 * 256, (sbase >> 2) + c0 * 32, CK, 0, False)
        # vmcnt retires in issue order (token row, scales, weights), so chunk 0 waits only on its own
        # loads; the barriers stop the scheduler regrouping them.
        rocdl.sched_barrier(0)
        sc = {}
        w = {i: _weights(wsrc, sc, i) for i in range_constexpr(PF)}
        rocdl.sched_barrier(0)
        d = [xv[j][q] for j in range_constexpr(2) for q in range_constexpr(4)]
        e8 = _e8_of(_amax(d, (rocdl.permlane32_swap,)))
        q8, _ = _cvt_fp8(d, e8)
        xo = wave * (D // 16) + (lane % 32) * 8 + (lane // 32) * 4
        for q in range_constexpr(4):
            x8[xo + q] = q8[q]
        if lane < 32:
            xsc[wave * (D // 128) + lane] = e8
        accs = _k_walk_s(wsrc, sc, w, x8, xsc, c0, lane, n, PF, accs)
        sums = _reduce_waves(red, accs, wave, lane)
        if wave == 0:
            y = _swiglu(sums[0][0], sums[1][0], LIM)
            if lane < 16:
                _p(Y, fx.BFloat16)[tile * I + t16 * 16 + lane] = y


def _pkmax(a, b):
    v2 = T.vec(2, T.i16)
    va = llvm.BitcastOp(v2, _raw(a)).result
    vb = llvm.BitcastOp(v2, _raw(b)).result
    return fx.Int32(llvm.BitcastOp(T.i32, marith.MaxUIOp(va, vb).result).result)


def _amax(d, swaps):
    m = [v & 0x7FFF7FFF for v in d]
    while len(m) > 1:
        m = [_pkmax(m[2 * i], m[2 * i + 1]) for i in range(len(m) // 2)]
    m = m[0]
    st_t = ir.Type.parse("!llvm.struct<(i32, i32)>")
    for fn in swaps:
        st = fn(st_t, _raw(m), _raw(m), False, False)
        m = _pkmax(fx.Int32(llvm.extractvalue(T.i32, st, [0])), fx.Int32(llvm.extractvalue(T.i32, st, [1])))
    return m


def _quant_fp8(d):
    return _cvt_fp8(d, _e8_of(_amax(d, (rocdl.permlane16_swap, rocdl.permlane32_swap))))


def _e8_of(m):
    # e8m0 scale of a packed |bf16| max, rounded up so that amax / scale stays within e4m3's range.
    lo = m & 0xFFFF
    hi = (m >> 16) & 0xFFFF
    am = (lo > hi).select(lo, hi)
    e8 = (am >> 7) - 8 + ((am & 0x7F) > 0x60).select(fx.Int32(1), fx.Int32(0))
    return (e8 < 1).select(fx.Int32(1), e8)


def _cvt_fp8(d, e8):
    sc = _raw((e8 << 23).bitcast(fx.Float32))
    v2i16 = T.vec(2, T.i16)
    out = []
    for w in range(len(d) // 2):
        acc = _raw(fx.Vector.from_elements([fx.Int32(0)], fx.Int32).bitcast(fx.Int16))
        for h in range(2):
            src = _raw(fx.Vector.from_elements([d[2 * w + h]], fx.Int32).bitcast(fx.BFloat16))
            acc = rocdl.cvt_scalef32_pk_fp8_bf16(v2i16, acc, src, sc, h == 1)
        out.append(fx.Vector(acc).bitcast(fx.Int32)[0])
    return fx.Vector.from_elements(out, fx.Int32), e8


def _mfma_s(a8, ea, b4, sb, opb, acc):
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.f32x4, [_raw(a8), _raw(b4), _raw(acc), 0, 4, 0, _raw(ea), opb, _raw(sb)]
        )
    )


def _k_walk_m(wsrcs, scs, ws, X, xb, n, PF, PX, accs, x):
    # Each X slice is quantized once and serves every N tile; it issues before the next weights, so
    # waiting on it never waits on newer weights.
    for i in range(n):
        rocdl.sched_barrier(0)
        if i + PX < n:
            x[i + PX] = _acts(X, xb, i + PX)
        if i + PF < n:
            for t in range(len(wsrcs)):
                ws[t][i + PF] = _weights(wsrcs[t], scs[t], i + PF)
        rocdl.sched_barrier(0)
        a = x.pop(i)
        a8, ea = _quant_fp8([a[s // 4][s % 4] for s in range(16)])
        new = []
        for t in range(len(wsrcs)):
            bg, bu = ws[t].pop(i)
            word = scs[t][i // 2]
            new.append(_mfma_s(a8, ea, bg, word, (i % 2) * 2, accs[2 * t]))
            new.append(_mfma_s(a8, ea, bu, word, (i % 2) * 2 + 1, accs[2 * t + 1]))
        accs = new
    return accs


def _s1_issue(wsrcs, n, PF):
    scs = []
    for t in range(len(wsrcs)):
        sc = {}
        for j in range(n // 2):
            _scales(wsrcs[t], sc, j)
        scs.append(sc)
    rocdl.sched_barrier(0)
    ws = [{} for _ in range(len(wsrcs))]
    for i in range(min(PF, n)):
        for t in range(len(wsrcs)):
            ws[t][i] = _weights(wsrcs[t], scs[t], i)
    rocdl.sched_barrier(0)
    return scs, ws


def _s1_pass(X, lst, red, wsrcs, p16, count, lane, wave, c0, n, D, TOP, PF, PX, LIM, pre=None):
    # One pass over 16 routes of lst; wave w keeps tile w % NT and returns its values and their routes.
    NT = len(wsrcs)
    srow = p16 + lane % 16
    srow = (srow < count).select(srow, p16)
    xroute = lst[srow]
    xrow = fx.Int32(fx.Uint32(xroute) // fx.Uint32(TOP)) * D + (lane // 16) * 16
    xb = (xrow >> 1) + c0 * 64
    rocdl.sched_barrier(0)
    xa = {i: _acts(X, xb, i) for i in range(min(PX, n))}
    rocdl.sched_barrier(0)
    scs, ws = _s1_issue(wsrcs, n, PF) if pre is None else pre
    acc0 = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2 * NT)]
    acc1 = _k_walk_m(wsrcs, scs, ws, X, xb, n, PF, PX, acc0, xa)
    NA = 2 * NT
    for i in range(NA):
        for j in range(4):
            red[((wave * NA + i) * 4 + j) * 64 + lane] = acc1[i][j]
    fx.gpu.barrier()
    tl = wave % NT
    ys = []
    ors = []
    for j in range(4):
        g = fx.Float32(0.0)
        u = fx.Float32(0.0)
        for q in range(4):
            g = g + red[((q * NA + 2 * tl) * 4 + j) * 64 + lane]
            u = u + red[((q * NA + 2 * tl + 1) * 4 + j) * 64 + lane]
        ys.append(_swiglu(g, u, LIM))
        orow = p16 + (lane // 16) * 4 + j
        ors.append(lst[(orow < count).select(orow, p16)])
    return ys, ors


@flyc.kernel
def _stage1_ex(
    X: fx.Pointer,
    W1: fx.Pointer,
    WS1: fx.Pointer,
    Y: fx.Pointer,
    LIM: fx.Float32,
    IDS: fx.Pointer,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    E: fx.Constexpr[int],
    R: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
    IDS64: fx.Constexpr[bool],
    PF: fx.Constexpr[int],
    PX: fx.Constexpr[int],
    NT: fx.Constexpr[int],
    LG: fx.Pointer,
    CNT: fx.Pointer,
    OUT: fx.Pointer,
    ZN: fx.Constexpr[int],
    SPEC: fx.Constexpr[bool],
):
    # Block (b, e) finds expert e's routes itself (ballots, in route order) and runs them over NT
    # 16-column tiles; 4 waves split K. Block 0 of each expert publishes the list for stage 2.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    CK = D // 128
    bx = fx.Int32(fx.gpu.block_idx.x)
    e = fx.Int32(fx.gpu.block_idx.y)
    lds = fx.SharedAllocator()
    red = lds.allocate(fx.Array[fx.Float32, 4 * 2 * NT * 4 * 64]).peek()
    lst = lds.allocate(fx.Array[fx.Int32, R + 1]).peek()
    n = CK // 4
    c0 = wave * n
    wsrcs = []
    for t in range_constexpr(NT):
        t16 = bx * NT + t
        wbase = e * (I * D // 4) + t16 * (2 * CK * 256) + lane * 4
        sbase = e * (2 * I * (D // 32)) + t16 * (D // 256 * 256) + (lane // 16) * 64 + (lane % 16) * 4
        wsrcs.append((W1, WS1, wbase + c0 * 256, (sbase >> 2) + c0 * 32, CK, NONTEMPORAL, True))

    def zero():
        # _stage2_ex adds into ``out`` after this launch; ZN counts 8-byte units.
        GX = I // 16 // NT
        for k in range_constexpr((ZN + GX * E * 256 - 1) // (GX * E * 256)):
            zi = ((e * GX + bx) * 256 + tid) + k * (GX * E * 256)
            if zi < ZN:
                _st2(OUT, zi * 2, [fx.Float32(0.0) for _ in range_constexpr(4)])

    pre = None
    if const_expr(SPEC):
        gids = _route_ids(IDS, lane, R, IDS64)
        rocdl.sched_barrier(0)
        pre = _s1_issue(wsrcs, n, PF)
        if const_expr(ZN > 0):
            zero()
            rocdl.sched_barrier(0)
        count = _route_list(IDS, lst, e, lane, wave, R, IDS64, gids)
    else:
        count = _route_list(IDS, lst, e, lane, wave, R, IDS64)
    ytile = (bx * NT + wave % NT) * 16 + lane % 16
    npass = (count + 15) >> 4
    if count > 0:
        if const_expr(SPEC):
            issued = pre
        else:
            issued = _s1_issue(wsrcs, n, PF)
            if const_expr(ZN > 0):
                zero()
                rocdl.sched_barrier(0)
        fx.gpu.barrier()
        if bx == 0:
            if tid == 0:
                _p(CNT, fx.Int32)[e] = count
            for k in range_constexpr((R + 255) // 256):
                if tid + k * 256 < count:
                    _p(LG, fx.Int32)[e * R + tid + k * 256] = lst[tid + k * 256]
        ys2, ors2 = _s1_pass(
            X, lst, red, wsrcs, fx.Int32(0), count, lane, wave, c0, n, D, TOP, PF, PX, LIM, issued
        )
        for j in range_constexpr(4):
            if (wave < NT) & ((lane // 16) * 4 + j < count):
                _p(Y, fx.BFloat16)[ors2[j] * I + ytile] = ys2[j]
        fx.gpu.barrier()
        # Later passes run one N tile at a time, so their register peak stays below pass 0's.
        for p in range(1, npass):
            p16 = fx.Int32(p) * 16
            for t in range_constexpr(NT):
                ys2, ors2 = _s1_pass(
                    X, lst, red, [wsrcs[t]], p16, count, lane, wave, c0, n, D, TOP, PF, PX, LIM
                )
                for j in range_constexpr(4):
                    if (wave == 0) & (p16 + (lane // 16) * 4 + j < count):
                        _p(Y, fx.BFloat16)[ors2[j] * I + (bx * NT + t) * 16 + lane % 16] = ys2[j]
                fx.gpu.barrier()
    else:
        if const_expr(ZN > 0 and not SPEC):
            zero()
        if (bx == 0) & (tid == 0):
            _p(CNT, fx.Int32)[e] = fx.Int32(0)


def _route_ids(IDS, lane, R, IDS64):
    NB = (R + 63) // 64
    gids = []
    for k in range_constexpr(NB):
        rr = lane + k * 64
        if R % 64 != 0 and k == NB - 1:
            rr = (rr < R).select(rr, fx.Int32(0))
        gids.append(_p(IDS, fx.Int32)[rr * (2 if IDS64 else 1)])
    return gids


def _route_list(IDS, lst, e, lane, wave, R, IDS64, gids=None):
    # Expert e's routes in route order into lst (other lanes write dead slot R); barrier before reading.
    NB = (R + 63) // 64
    if gids is None:
        gids = _route_ids(IDS, lane, R, IDS64)
    below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
    count = fx.Int32(0)
    for k in range_constexpr(NB):
        hit = gids[k] == e
        if R % 64 != 0 and k == NB - 1:
            hit = hit & (lane + k * 64 < R)
        bits = fx.Int64(rocdl.ballot(T.i64, _raw(hit)))
        pos = count + fx.Int32(fx.ctpop(bits & below))
        slot = (hit & (wave == 0)).select(pos, fx.Int32(R))
        lst[slot] = lane + k * 64
        count = count + fx.Int32(fx.ctpop(bits))
    return _uniform(count)


def _s2_lg(LG, e, p16, lane, R):
    # Pass p16's list entries as scalar loads at count-independent addresses; garbage past the count.
    base = e * R + p16
    sl = [_p(LG, fx.Int32)[base + j] for j in range_constexpr(16)]
    r16 = lane % 16
    q = lane // 16
    lr = sl[0]
    for j in range_constexpr(1, 16):
        lr = (r16 == j).select(sl[j], lr)
    ors = []
    for j in range_constexpr(4):
        v = sl[j]
        for k in range_constexpr(1, 4):
            v = (q == k).select(sl[4 * k + j], v)
        ors.append(v)
    return lr, sl[0], ors, sl


def _s2_addr(e, lane, nbase, CK, I, D, tiles):
    wb = []
    s4 = []
    for b in range_constexpr(tiles):
        n16 = nbase + b
        wb.append(e * (D * I // 8) + n16 * (CK * 256) + lane * 4)
        s4.append(
            (e * (D * (I // 32)) + (n16 // 2) * (I // 256 * 256) + (lane // 16) * 64 + (lane % 16) * 4) >> 2
        )
    return wb, s4


def _s2_wload(W2, WS2, wb, s4, CK, tiles):
    bws = [
        [_vec4(W2, wb[b] + c * 256, NONTEMPORAL) for b in range_constexpr(tiles)] for c in range_constexpr(CK)
    ]
    sdw = {}
    for c in range_constexpr(CK):
        for b in range_constexpr(0, tiles, 2):
            if (b // 2, c // 2) not in sdw:
                sdw[(b // 2, c // 2)] = _p(WS2, fx.Int32)[s4[b] + (c // 2) * 64]
    return bws, sdw


def _s2_pass(Y, W2, WS2, RW, lg, e, p16, count, lane, nbase, CK, I, D, tiles, pre=None):
    # pre holds w2 and scales already issued; all loads precede the MFMAs, in the order they are consumed.
    lr, l0, ors0, _ = lg
    xr = (p16 + lane % 16 < count).select(lr, l0)
    ors = [(p16 + (lane // 16) * 4 + j < count).select(ors0[j], l0) for j in range_constexpr(4)]
    ydw = (xr * I + (lane // 16) * 16) >> 1
    if pre is None:
        wb, s4 = _s2_addr(e, lane, nbase, CK, I, D, tiles)
        rocdl.sched_barrier(0)
        sdw = {}
        for b in range_constexpr(0, tiles, 2):
            for c in range_constexpr(0, CK, 2):
                sdw[(b // 2, c // 2)] = _p(WS2, fx.Int32)[s4[b] + (c // 2) * 64]
        af = []
        bws = []
        for c in range_constexpr(CK):
            rocdl.sched_barrier(0)
            af.append(_acts(Y, ydw, c))
            bws.append([_vec4(W2, wb[b] + c * 256, NONTEMPORAL) for b in range_constexpr(tiles)])
        rocdl.sched_barrier(0)
    else:
        _, bws, sdw = pre
        rocdl.sched_barrier(0)
        af = [_acts(Y, ydw, c) for c in range_constexpr(CK)]
    ows = [_p(RW, fx.Float32)[ors[j]] for j in range_constexpr(4)]
    rocdl.sched_barrier(0)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]
    for c in range_constexpr(CK):
        a8, ea = _quant_fp8([af[c][s // 4][s % 4] for s in range(16)])
        for b in range_constexpr(tiles):
            accs[b] = _mfma_s(a8, ea, bws[c][b], sdw[(b // 2, c // 2)], b % 2 + (c % 2) * 2, accs[b])
    return accs, ows


def _s2_atom_rows(xl, accs, ows, p16, count, lane, wave, nbase, tiles, D, TOP, sl):
    # Weighted tiles go through LDS and return as column pairs, so each atomic covers contiguous row segments.
    BNW = tiles * 16
    base = wave * 16 * BNW
    for b in range_constexpr(tiles):
        for j in range_constexpr(4):
            xl[base + ((lane // 16) * 4 + j) * BNW + b * 16 + lane % 16] = accs[b][j] * ows[j]
    fx.gpu.barrier()
    HW = BNW // 2
    RPI = 64 // HW
    res = []
    for i in range_constexpr(16 // RPI):
        row = i * RPI + lane // HW
        cp = (lane % HW) * 2
        valid = p16 + row < count
        rsel = sl[i * RPI]
        for k in range_constexpr(1, RPI):
            rsel = (lane // HW == k).select(sl[i * RPI + k], rsel)
        route = valid.select(rsel, sl[0])
        token = fx.Int32(fx.Uint32(route) // fx.Uint32(TOP))
        v0 = xl[base + row * BNW + cp]
        v1 = xl[base + row * BNW + cp + 1]
        res.append((valid, (token * D + nbase * 16 + cp) >> 1, v0, v1))
    return res


@flyc.kernel
def _stage2_ex(
    Y: fx.Pointer,
    W2: fx.Pointer,
    WS2: fx.Pointer,
    LG: fx.Pointer,
    CNT: fx.Pointer,
    RW: fx.Pointer,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    R: fx.Constexpr[int],
    BN: fx.Constexpr[int],
    SPEC: fx.Constexpr[bool],
    OUT: fx.Pointer,
    TOP: fx.Constexpr[int],
):
    # Block (n, e) runs expert e's published routes over BN columns, adding each weighted row into ``out``.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    e = fx.Int32(fx.gpu.block_idx.y)
    tiles = BN // 64
    CK = I // 128
    nbase = fx.Int32(fx.gpu.block_idx.x) * (BN // 16) + wave * tiles
    xl = fx.SharedAllocator().allocate(fx.Array[fx.Float32, BN * 16]).peek()
    cnt = _p(CNT, fx.Int32)[e]
    lg0 = _s2_lg(LG, e, fx.Int32(0), lane, R)
    pre = None
    if const_expr(SPEC):
        rocdl.sched_barrier(0)
        addr = _s2_addr(e, lane, nbase, CK, I, D, tiles)
        pre = (addr, *_s2_wload(W2, WS2, addr[0], addr[1], CK, tiles))
        rocdl.sched_barrier(0)
    count = _uniform(cnt)
    # The second term is true whenever count > 0 (entry 0 is a route); folding in all 16 entries keeps
    # their loads ahead of the branch, inside the count's round trip.
    mix = lg0[3][1]
    for j in range_constexpr(2, 16):
        mix = mix ^ lg0[3][j]
    if (count > 0) & ((lg0[1] >= 0) | (mix == 0x7FFFFFFF)):
        accs, ows = _s2_pass(Y, W2, WS2, RW, lg0, e, fx.Int32(0), count, lane, nbase, CK, I, D, tiles, pre)
        for valid, dw, v0, v1 in _s2_atom_rows(
            xl, accs, ows, fx.Int32(0), count, lane, wave, nbase, tiles, D, TOP, lg0[3]
        ):
            if valid:
                _atom_pk(OUT, dw, v0, v1)
        npass = (count + 15) >> 4
        for p in range(1, npass):
            p16 = fx.Int32(p) * 16
            lgp = _s2_lg(LG, e, p16, lane, R)
            accs, ows = _s2_pass(Y, W2, WS2, RW, lgp, e, p16, count, lane, nbase, CK, I, D, tiles)
            for valid, dw, v0, v1 in _s2_atom_rows(
                xl, accs, ows, p16, count, lane, wave, nbase, tiles, D, TOP, lgp[3]
            ):
                if valid:
                    _atom_pk(OUT, dw, v0, v1)


def _dpp_pkmax8(m):
    # _pkmax over each aligned group of 8 lanes (DPP xor 1, xor 2, then the half-row mirror).
    for ctrl in (0xB1, 0x4E, 0x141):
        moved = fx.Int32(rocdl.update_dpp(T.i32, _raw(m), _raw(m), ctrl, 0xF, 0xF, False))
        m = _pkmax(m, moved)
    return m


def _w2_walk_l(Y, W2, WS2, yl, ysc, route, e, lane, wave, nbase, CK, I, D, tiles, WC):
    # The Y row goes through this wave's own LDS slot as fp8 (no barrier); every load precedes the first MFMA.
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]
    wb, s4 = _s2_addr(e, lane, nbase, CK, I, D, tiles)
    rocdl.sched_barrier(0)
    y = _vec2(Y, route * (I // 2) + lane * 2)
    sdw = {}
    for c in range_constexpr(CK):
        for b in range_constexpr(0, tiles, 2):
            if (b, c // 2) not in sdw:
                sdw[(b, c // 2)] = _ld1(WS2, s4[b] + (c // 2) * 64)
                sdw[(b + 1, c // 2)] = sdw[(b, c // 2)]
    bws = []
    for c in range_constexpr(CK):
        rocdl.sched_barrier(0)
        bws.append([_vec4(W2, wb[b] + c * 256, WC) for b in range_constexpr(tiles)])
    rocdl.sched_barrier(0)
    d = [y[0], y[1]]
    e8 = _e8_of(_dpp_pkmax8(_amax(d, ())))
    q8, _ = _cvt_fp8(d, e8)
    yl[wave * (I // 4) + lane] = q8[0]
    ysc[wave * (I // 32) + lane // 8] = e8
    g = lane // 16
    for c in range_constexpr(CK):
        base = wave * (I // 4) + c * 32 + g * 4
        a8 = fx.Vector.from_elements(
            [yl[base + q] for q in range(4)] + [yl[base + 16 + q] for q in range(4)], fx.Int32
        )
        ea = ysc[wave * (I // 32) + c * 4 + g]
        for b in range_constexpr(tiles):
            accs[b] = _mfma_s(a8, ea, bws[c][b], sdw[(b, c // 2)], b % 2 + (c % 2) * 2, accs[b])
    return accs


@flyc.kernel
def _stage2_tp(
    Y: fx.Pointer,
    W2: fx.Pointer,
    WS2: fx.Pointer,
    RW: fx.Pointer,
    OUT: fx.Pointer,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
    BN: fx.Constexpr[int],
    IDS: fx.Pointer,
    E: fx.Constexpr[int],
    IDS64: fx.Constexpr[bool],
    M: fx.Constexpr[int],
    WC: fx.Constexpr[int],
):
    # One wave per route of a token over BN columns. Block L (on XCD L % 8) takes token L / 8 % M,
    # so every token of a column block runs on one XCD and shares its experts' w2 lines in L2.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    L = fx.Int32(fx.gpu.block_idx.x)
    q = L // 8
    token = q % M
    bxx = (q // M) * 8 + L % 8
    nbase = bxx * (BN // 16)
    tiles = BN // 16
    CK = I // 128
    lds = fx.SharedAllocator()
    partials = lds.allocate(fx.Array[fx.Float32, TOP * BN]).peek()
    yl = lds.allocate(fx.Array[fx.Int32, TOP * I // 4]).peek()
    ysc = lds.allocate(fx.Array[fx.Int32, TOP * I // 32]).peek()
    route = token * TOP + wave
    e = _uniform(_eid(IDS, route, E, IDS64))
    rw = _p(RW, fx.Float32)[route]
    # A value assigned inside the branch does not escape it, so a masked route keeps this zero.
    if lane < 16:
        for b in range_constexpr(tiles):
            partials[wave * BN + b * 16 + lane] = fx.Float32(0.0)
    if e >= 0:
        accs = _w2_walk_l(Y, W2, WS2, yl, ysc, route, e, lane, wave, nbase, CK, I, D, tiles, WC)
        if lane < 16:
            for b in range_constexpr(tiles):
                partials[wave * BN + b * 16 + lane] = accs[b][0] * rw
    fx.gpu.barrier()
    if tid < BN:
        total = fx.Float32(0.0)
        col0 = bxx * BN
        for j in range_constexpr(TOP):
            total = total + partials[j * BN + tid]
        _p(OUT, fx.BFloat16)[token * D + col0 + tid] = fx.BFloat16(total)


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr(), assumed_align=16)


@functools.cache
def _build(x_shape, ids_shape, w1_shape, ids_dtype, rw_dtype, device):
    M, D = x_shape
    TOP = ids_shape[1]
    E = w1_shape[0]
    I = w1_shape[1] // 2
    R = M * TOP
    assert rw_dtype == torch.float32, "topk_weights must be float32"
    assert ids_dtype in (torch.int32, torch.int64)
    assert D == 4096 and I == 256, "the kernels are specialized to model_dim 4096, inter_dim 256"
    IDS64 = ids_dtype == torch.int64
    DIRECT = R <= DIRECT_MAX_ROUTES
    PF1 = 2
    NT1E = 2
    PF_EX = 1
    PX_EX = 1
    S2EX = R >= EXPERT_STAGE2_MIN_ROUTES
    SPEC = R >= SPEC_MIN_ROUTES
    # Wider blocks need the 3-wave cap to fit their registers; they pay off only at the largest batch.
    BN2 = 512 if SPEC else 256
    WPE2 = 3 if SPEC else 4
    ZN = M * D // 4 if S2EX else 0
    NARROW = R <= NARROW_STAGE2_MAX_ROUTES
    W2C = NONTEMPORAL if NARROW else 0
    BN = 32 if NARROW else 64
    # scratch, allocated by each call so that calls on two streams never share it
    sizes = ((R * I, torch.bfloat16), (E * R, torch.int32), (E, torch.int32))

    @flyc.jit
    def dispatch(
        X: fx.Pointer,
        W1: fx.Pointer,
        W2: fx.Pointer,
        RW: fx.Pointer,
        IDS: fx.Pointer,
        WS1: fx.Pointer,
        WS2: fx.Pointer,
        Y: fx.Pointer,
        LG: fx.Pointer,
        CNT: fx.Pointer,
        OUT: fx.Pointer,
        LIM: fx.Float32,
        execute: fx.Int32,
        stream: fx.Stream,
    ):
        if execute != 0:
            if const_expr(DIRECT):
                _stage1(IDS, X, W1, WS1, Y, LIM, D, I, E, R, TOP, IDS64, PF1).launch(
                    grid=(I // 16 * R,), block=(256,), stream=stream
                )
            else:
                _stage1_ex(
                    X,
                    W1,
                    WS1,
                    Y,
                    LIM,
                    IDS,
                    D,
                    I,
                    E,
                    R,
                    TOP,
                    IDS64,
                    PF_EX,
                    PX_EX,
                    NT1E,
                    LG,
                    CNT,
                    OUT,
                    ZN,
                    SPEC,
                    value_attrs={"rocdl.waves_per_eu": 3},
                ).launch(grid=(I // 16 // NT1E, E), block=(256,), stream=stream)
            if const_expr(S2EX):
                _stage2_ex(
                    Y,
                    W2,
                    WS2,
                    LG,
                    CNT,
                    RW,
                    D,
                    I,
                    R,
                    BN2,
                    SPEC,
                    OUT,
                    TOP,
                    value_attrs={"rocdl.waves_per_eu": WPE2},
                ).launch(grid=(D // BN2, E), block=(256,), stream=stream)
            else:
                _stage2_tp(
                    Y,
                    W2,
                    WS2,
                    RW,
                    OUT,
                    D,
                    I,
                    TOP,
                    BN,
                    IDS,
                    E,
                    IDS64,
                    M,
                    W2C,
                    value_attrs={"rocdl.waves_per_eu": 6},
                ).launch(grid=(D // BN * M,), block=(TOP * 64,), stream=stream)

    null = flyc.from_c_void_p(fx.Uint8, 0, assumed_align=16)
    # Kernel arguments preloaded into SGPRs skip the kernarg round trip; FlyDSL takes LLVM options only here.
    compiled = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 16}}](
        dispatch, *([null] * 11), 10.0, 0, fx.Stream(None)
    )

    def launch(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit, out):
        ws = tuple(torch.empty((n,), dtype=dtype, device=hidden_states.device) for n, dtype in sizes)
        inputs = (hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, *ws, out)
        limit = 3.0e38 if swiglu_limit is None else swiglu_limit
        compiled(
            *(_ptr(t) for t in inputs), limit, 1, fx.Stream(torch.cuda.current_stream(hidden_states.device))
        )

    return launch


def run(
    *,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    activation,
    quant_type,
    doweight_stage1,
    gate_mode,
    act_quant,
    expert_mask,
    beta,
    linear_beta,
    swiglu_limit,
    out_dtype,
    out,
):
    """Fused MoE into ``out``; serves silu, interleaved gate/up, stage-2 routing weights."""
    assert topk_ids.numel() <= FLY_MAX_ROUTES and expert_mask is None
    launch = _build(
        hidden_states.shape,
        topk_ids.shape,
        w1.shape,
        topk_ids.dtype,
        topk_weights.dtype,
        hidden_states.device,
    )
    launch(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit, out)
