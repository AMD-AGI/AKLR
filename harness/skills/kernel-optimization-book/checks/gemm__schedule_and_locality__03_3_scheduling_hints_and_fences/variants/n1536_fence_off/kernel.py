"""BF16 NT GEMM (out = a @ b.T) in FlyDSL: MFMA tiles fed by a swizzled LDS DMA ring.
Small batches split K across co-resident workgroups of one launch, which publish FP32
partials and sum them in a fixed slice order, so results are bitwise reproducible."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf, vector
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

N_DIM = 1536
K_DIM = 7168
CUS = 256
XCDS = 8
LDS_BYTES = 160 * 1024
# Split grids are co-resident, so this bound on polls only guards against a hang.
SPIN_LIMIT = 1 << 22
SCHED_MFMA = 0x008
SCHED_DS_READ = 0x100


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _resource(ptr, nbytes):
    base = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr"), _raw(fx.Int64(fx.ptrtoint(ptr)))
    ).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base,
        _raw(arith.constant(0, type=T.i16)),
        _raw(arith.constant(nbytes, type=T.i64)),
        _raw(arith.constant((7 << 12) | (4 << 15), type=T.i32)),
    ).result


def _ptr(tensor, dtype):
    return from_c_void_p(dtype, tensor.data_ptr(), assumed_align=16)


def _config(m):
    """Keyword arguments of _build for a batch of m rows."""
    if m <= 112:
        # Flagged planes beat (value, tag) pairs once the hand-off is bandwidth-bound.
        bm = (m + 15) // 16 * 16
        tile = {"bm": bm, "bn": 48, "bk": 128, "split": 8, "wm": 1, "wn": 3}
        tile["stagger"] = 1 if bm in (48, 96, 112) else 0
        if m <= 48:
            return {**tile, "stages": 4, "pf": False}
        flagged = {**tile, "flags": True, "town": m != 64}
        if bm == 112:
            return {**flagged, "stages": 3, "bst": 4, "fence": False}
        return {**flagged, "stages": 4 if bm == 64 else 3, "fence": m % bm == 0}
    if m <= 896:
        bm, bn = 112, 192
        tiles = (m + bm - 1) // bm * (N_DIM // bn)
        split = 4
        while split < 16 and tiles * split * 2 <= CUS:
            split *= 2
        tile = {"bm": bm, "bn": bn, "bk": 64, "split": split, "wm": 1, "wn": 12}
        return {**tile, "stages": 4, "bst": 3, "flags": True, "depad": True}
    if m <= 1024:
        tile = {"bm": 64, "bn": 96, "bk": 128, "wm": 2, "wn": 2, "ng": 4}
        return {**tile, "stages": 3, "bst": 4}
    if m <= 2816:
        bm, bn, split = 176, 192, 2
        full = (m + bm - 1) // bm * (N_DIM // bn) * split == CUS
        tile = {"bm": bm, "bn": bn, "bk": 64, "split": split, "wm": 1, "wn": 12}
        return {**tile, "stages": 3, "flags": True, "xmap": full}
    if m <= 4096:
        tile = {"bm": 96, "bn": 192, "bk": 64, "wm": 2, "wn": 4, "ng": 2}
        return {**tile, "stages": 4, "bst": 3}
    big = {"bk": 64, "stages": 3, "bst": 2, "ilv": (0, 1, 2)}
    if m <= 12287:
        # The row height whose tiles fill the CUs in whole rounds most fully.
        bm = min((256, 224), key=lambda b: -((m + b - 1) // b * (N_DIM // 256)) % CUS)
        if bm == 256:
            return {**big, "bm": 256, "bn": 256, "wm": 4, "wn": 2}
        return {**big, "bm": 224, "bn": 256, "wm": 2, "wn": 4, "depad": True}
    return {**big, "bm": 256, "bn": 192, "wm": 4, "wn": 2, "ng": 2}


def _build(
    m,
    bm,
    bn,
    bk,
    wm,
    wn,
    stages,
    split=1,
    ng=1,
    flags=False,
    bst=None,
    pf=True,
    fence=True,
    stagger=0,
    town=False,
    xmap=False,
    ilv=None,
    depad=False,
):
    n, k = N_DIM, K_DIM
    threads = wm * wn * 64
    ksteps = bk // 32
    rm, rn = bm // (wm * 16), bn // (wn * 16)
    kpart = k // split
    loops = kpart // bk
    assert bm % (wm * 16) == 0 and bn % (wn * 16) == 0
    assert n % bn == 0 and kpart % bk == 0 and loops >= stages >= 2
    assert bn * bk % (threads * 8) == 0
    # A is copied in whole DMA rounds. With depad a stage holds exactly bm rows, and
    # the last round's surplus waves still load (keeping vmcnt uniform) into scratch.
    a_loads = (bm * bk + threads * 8 - 1) // (threads * 8)
    a_exact = bm * bk // 8
    depad = depad and a_loads * threads > a_exact
    if depad:
        assert (a_exact - (a_loads - 1) * threads) % 64 == 0
    a_stage = a_exact * 8 if depad else a_loads * threads * 8
    dummy = 64 * 8 if depad else 0
    sb = stages if bst is None else bst
    assert sb == stages or (pf and sb >= 2)
    deep = max(stages, sb)
    assert (stages * a_stage + sb * bn * bk + dummy) * 2 <= LDS_BYTES
    b_loads = bn * bk // (threads * 8)
    per_tile = a_loads + b_loads
    assert (stages - 2) * per_tile < 63
    n_tiles = n // bn
    m_tiles = (m + bm - 1) // bm
    mp = m_tiles * bm
    assert n_tiles % ng == 0
    band_w = n_tiles // ng
    band_sz = m_tiles * band_w
    q8, rem8 = divmod(m_tiles * n_tiles, XCDS)
    chunks = bk // 8
    a_guard = m % bm != 0 or (not depad and a_loads * threads > a_exact)
    swap = split == 1
    # Workspace (FP32): with flags, split partial planes in MFMA fragment order, then
    # a cache line of slice flags per tile; without, split planes of (value, tag) pairs.
    frag_groups = rm * rn * threads
    plane_elems = m_tiles * n_tiles * split * frag_groups * 4
    if split == 1:
        ws_elems = 4
    elif flags:
        ws_elems = plane_elems + m_tiles * n_tiles * 32
    else:
        ws_elems = 2 * split * mp * n
    ws_bytes = ws_elems * 4
    assert split == 1 or (wm == 1 and split <= 32)
    assert split == 1 or m_tiles * n_tiles * split <= CUS

    # ilv = (lead, reads, mfmas): lead MFMAs, then groups of `reads` LDS reads each
    # followed by `mfmas` MFMAs, then the rest, in each pf scheduling region.
    ilv_plan = []
    if ilv is not None:
        lead, rr, mm = ilv
        left, nr = rm * rn, rm + rn
        if lead:
            ilv_plan.append((SCHED_MFMA, lead))
            left -= lead
        while nr > 0:
            ilv_plan.append((SCHED_DS_READ, min(rr, nr)))
            nr -= min(rr, nr)
            if left > 0:
                ilv_plan.append((SCHED_MFMA, min(mm, left)))
                left -= min(mm, left)
        if left > 0:
            ilv_plan.append((SCHED_MFMA, left))

    if depad:

        @fx.struct
        class Storage:
            a: fx.Array[fx.BFloat16, stages * a_stage, 16]
            b: fx.Array[fx.BFloat16, sb * bn * bk, 16]
            d: fx.Array[fx.BFloat16, dummy, 16]

    else:

        @fx.struct
        class Storage:
            a: fx.Array[fx.BFloat16, stages * a_stage, 16]
            b: fx.Array[fx.BFloat16, sb * bn * bk, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_tile(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, W: fx.Pointer):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        if const_expr(split > 1 and xmap):
            # An XCD gets a quarter of one K half's tiles, sharing A and B rows in L2.
            assert split == 2 and m_tiles == 16 and n_tiles == 8
            x = bid % XCDS
            loc = bid // XCDS
            part = x % 2
            g = x // 2
            mband = (g % 2) * 8 + loc // 4
            ntile = (g // 2) * 4 + loc % 4
            tile = mband * n_tiles + ntile
            mo = mband * bm
            no = ntile * bn
        elif const_expr(split > 1):
            part = bid % split
            tile = bid // split
            mo = tile // n_tiles * bm
            no = tile % n_tiles * bn
        else:
            # Each XCD walks a contiguous banded run of tiles for L2 reuse of A and B.
            part = 0
            x = bid % XCDS
            loc = bid // XCDS
            if const_expr(rem8 > 0):
                logical = x * q8 + loc + (x < rem8).select(x, fx.Int32(rem8))
            else:
                logical = x * q8 + loc
            band = logical // band_sz
            rest = logical % band_sz
            mo = rest // band_w * bm
            no = (band * band_w + rest % band_w) * bn
        ko = part * kpart
        if const_expr(stagger > 0):
            # Tiles start at different K blocks so a launch does not fetch one at once.
            assert split > 1
            kst = tile * stagger % loops

        def kblk(j):
            if const_expr(stagger > 0):
                v = fx.Int32(j) + kst
                v = (v >= loops).select(v - loops, v)
                return ko + v * bk
            return ko + j * bk

        wave_m = wave // wn * (bm // wm)
        wave_n = wave % wn * (bn // wn)
        shared = fx.SharedAllocator().allocate(Storage).peek()
        ap = shared.a.ptr
        bp = shared.b.ptr
        ar = _resource(A, m * k * 2)
        br = _resource(B, n * k * 2)
        a_lds = fx.Int32(fx.ptrtoint(ap))
        b_lds = fx.Int32(fx.ptrtoint(bp))
        if const_expr(depad):
            d_lds = fx.Int32(fx.ptrtoint(shared.d.ptr))

        def dma(rsrc, lds_base, stage_elems, origin, guard, koff, stage, nloads):
            for j in range_constexpr(nloads):
                linear = j * threads + tid
                row = linear // chunks
                col = (linear % chunks) * 8
                swz = col ^ ((row % chunks) * 8)
                grow = origin + row
                if const_expr(guard):
                    grow = (grow < m).select(grow, fx.Int32(0))
                byte_offset = fx.Int32((grow * k + koff + swz) * 2)
                lds_addr = lds_base + stage * (stage_elems * 2)
                lds_addr += wave * 1024 + j * threads * 16
                if const_expr(depad and rsrc is ar and j == nloads - 1):
                    dead = wave * 64 >= a_exact - j * threads
                    byte_offset = dead.select(fx.Int32(m * k * 2), byte_offset)
                    lds_addr = dead.select(d_lds, lds_addr)
                uniform_addr = rocdl.readfirstlane(T.i32, _raw(lds_addr))
                llvm.InlineAsmOp(
                    None,
                    [uniform_addr, _raw(byte_offset), rsrc],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen lds",
                    "s,v,s,~{memory}",
                    has_side_effects=True,
                )

        def copy_tile(koff, stage):
            dma(br, b_lds, bn * bk, no, False, koff, stage, b_loads)
            dma(ar, a_lds, a_stage, mo, a_guard, koff, stage, a_loads)

        def wait_tile(count):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({count})\n\ts_barrier",
                "~{memory}",
                has_side_effects=True,
            )

        def dispatch_tag():
            """A value unique to this dispatch on its queue."""
            did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
            qptr = llvm.call_intrinsic(
                ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], []
            )
            tag64 = fx.Int64(arith.xori(did, llvm.PtrToIntOp(T.i64, qptr).result))
            tag = fx.Int32(tag64) ^ fx.Int32(tag64 >> 32) ^ fx.Int32(0x5A3C96E1)
            return rocdl.readfirstlane(T.i32, _raw(tag))

        def frags(stage, kq, stage_b=None):
            if const_expr(stage_b is None):
                stage_b = stage
            av = []
            bv = []
            col = kq * 32 + lane // 16 * 8
            for i in range_constexpr(rm):
                row = wave_m + i * 16 + lane % 16
                swz = col ^ ((row % chunks) * 8)
                off = stage * a_stage + row * bk + swz
                av.append(
                    fx.ptr_load(
                        ap + off, result_type=fx.Vector.make_type(8, fx.BFloat16)
                    )
                )
            for j in range_constexpr(rn):
                row = wave_n + j * 16 + lane % 16
                swz = col ^ ((row % chunks) * 8)
                off = stage_b * (bn * bk) + row * bk + swz
                bv.append(
                    fx.ptr_load(
                        bp + off, result_type=fx.Vector.make_type(8, fx.BFloat16)
                    )
                )
            return av + bv

        def mma(fr, accumulators):
            updated = list(accumulators)
            for i in range_constexpr(rm):
                for j in range_constexpr(rn):
                    p = i * rn + j
                    # C^T tiles give the single-pass epilogue four columns per lane.
                    x, y = (
                        (fr[rm + j], fr[i]) if const_expr(swap) else (fr[i], fr[rm + j])
                    )
                    updated[p] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [x, y, updated[p], 0, 0, 0]
                    )
            return updated

        def compute(stage, accumulators):
            for kq in range_constexpr(ksteps):
                accumulators = mma(frags(stage, kq), accumulators)
            return accumulators

        zero = arith.constant_vector(0.0, T.vec(4, T.f32))
        nfr = rm + rn

        def sync_tile(count):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt lgkmcnt(0)\n\ts_waitcnt vmcnt({count})\n\ts_barrier",
                "~{memory}",
                has_side_effects=True,
            )

        # At mid-tile j (negative: before the pf loop) the shallower operand's tile
        # j + depth issues before the deeper one's; wait counts simulate that order.
        order = (
            (("b", sb), ("a", stages)) if sb <= stages else (("a", stages), ("b", sb))
        )
        events = []
        for j in range_constexpr(-deep, loops):
            for op, depth in order:
                if const_expr(0 <= j + depth < loops):
                    events.append((op, j + depth, j))

        def pending(it):
            done = [e for e in events if e[2] < max(it, 0)]
            need = max(q for q, e in enumerate(done) if e[1] == it + 1)
            count = sum(a_loads if e[0] == "a" else b_loads for e in done[need + 1 :])
            assert count < 64  # s_waitcnt vmcnt field width
            return count

        steady = pending(0) if pf else 0
        assert not pf or all(pending(t) == steady for t in range(loops - deep))

        def interleave():
            for mask, size in ilv_plan:
                rocdl.sched_group_barrier(mask, size, 0)

        def pf_step(sa, sbi, f0, accumulators, it, tail):
            # Each step's MFMAs cover the next step's fragment loads; mid-tile the
            # stages refill, and the last step covers the next tile's first fragments.
            acc_ = accumulators
            cur = f0
            for kq in range_constexpr(1, ksteps):
                nxt = frags(sa, kq, sbi)
                acc_ = mma(cur, acc_)
                interleave()
                cur = nxt
            na = (sa + 1) % stages
            nb = (sbi + 1) % sb
            if const_expr(tail is None or tail < loops - 1):
                if const_expr(fence):
                    rocdl.sched_barrier(0)
                sync_tile(steady if tail is None else pending(tail))
                for op, depth in order:
                    t = fx.Int32(it) if const_expr(tail is None) else tail
                    if const_expr(tail is None or tail + depth < loops):
                        if const_expr(op == "a"):
                            dma(
                                ar,
                                a_lds,
                                a_stage,
                                mo,
                                a_guard,
                                kblk(t + depth),
                                sa,
                                a_loads,
                            )
                        else:
                            dma(
                                br,
                                b_lds,
                                bn * bk,
                                no,
                                False,
                                kblk(t + depth),
                                sbi,
                                b_loads,
                            )
                f0n = frags(na, 0, nb)
            else:
                f0n = None
            acc_ = mma(cur, acc_)
            if const_expr(f0n is not None):
                interleave()
            return na, nb, f0n, acc_

        if const_expr(pf):
            assert loops > deep
            for e in events:
                if const_expr(e[2] < 0):
                    if const_expr(e[0] == "a"):
                        dma(
                            ar,
                            a_lds,
                            a_stage,
                            mo,
                            a_guard,
                            kblk(e[1]),
                            fx.Int32(e[1]),
                            a_loads,
                        )
                    else:
                        dma(
                            br,
                            b_lds,
                            bn * bk,
                            no,
                            False,
                            kblk(e[1]),
                            fx.Int32(e[1]),
                            b_loads,
                        )
            sync_tile(pending(-1))
            f_init = frags(fx.Int32(0), 0, fx.Int32(0))
            initial = [fx.Int32(0), fx.Int32(0)] + f_init + [zero] * (rm * rn)
            for it, state in range(0, loops - deep, 1, init=initial):
                na, nb, f0n, upd = pf_step(
                    state[0], state[1], state[2 : 2 + nfr], state[2 + nfr :], it, None
                )
                rocdl.sched_barrier(0)
                result = yield [na, nb] + f0n + upd
            sa_ = result[0]
            sb_ = result[1]
            fcur = result[2 : 2 + nfr]
            acc = result[2 + nfr :]
            for s in range_constexpr(loops - deep, loops):
                sa_, sb_, fcur, acc = pf_step(sa_, sb_, fcur, acc, None, s)
        else:
            for s in range_constexpr(stages - 1):
                copy_tile(kblk(s), fx.Int32(s))
            initial = [fx.Int32(0)] + [zero] * (rm * rn)
            for it, state in range(0, loops - (stages - 1), 1, init=initial):
                stage = state[0]
                wait_tile((stages - 2) * per_tile)
                write_stage = (stage + (stages - 1)) % stages
                copy_tile(kblk(fx.Int32(it) + (stages - 1)), write_stage)
                updated = compute(stage, state[1:])
                rocdl.sched_barrier(0)
                result = yield [(stage + 1) % stages] + updated
            stage = result[0]
            acc = result[1:]
            for s in range_constexpr(stages - 1):
                wait_tile((stages - 2 - s) * per_tile)
                acc = compute(stage, acc)
                if const_expr(s < stages - 2):
                    stage = (stage + 1) % stages

        if const_expr(split > 1 and not flags):
            # Each slice publishes (value, dispatch tag) pairs; each workgroup polls its
            # share until every slice carries this dispatch's tag, then sums in order.
            wr = _resource(W, ws_bytes)
            tag_v = dispatch_tag()
            for i in range_constexpr(rm):
                for j in range_constexpr(rn):
                    col = no + wave_n + j * 16 + lane % 16
                    for v in range_constexpr(4):
                        row = mo + wave_m + i * 16 + lane // 16 * 4 + v
                        value = vector.extract(_raw(acc[i * rn + j]), [], [v])
                        pair = vector.from_elements(
                            T.vec(2, T.i32),
                            [arith.bitcast(T.i32, value), tag_v],
                        )
                        offset = fx.Int32((part * (mp * n) + row * n + col) * 8)
                        rocdl.raw_ptr_buffer_store(
                            pair,
                            wr,
                            _raw(offset),
                            _raw(fx.Int32(0)),
                            aux=ir.IntegerAttr.get(T.i32, 16),
                        )
            cr = _resource(C, m * n * 2)
            share = bm * bn // split
            slots = (share + threads - 1) // threads
            rows = []
            cols = []
            oks = []
            for t in range_constexpr(slots):
                e = part * share + t * threads + tid
                rows.append(mo + e // bn)
                cols.append(no + e % bn)
                if const_expr(share % threads == 0 or t < slots - 1):
                    oks.append(rows[t] < m)
                else:
                    oks.append((t * threads + tid < share) & (rows[t] < m))
            # A later slot holds a later row, so the first slot being live covers all.
            if oks[0]:
                offsets = []
                for t in range_constexpr(slots):
                    for q in range_constexpr(split):
                        off = fx.Int32((q * (mp * n) + rows[t] * n + cols[t]) * 8)
                        if const_expr(t > 0):
                            off = oks[t].select(off, fx.Int32(0))
                        offsets.append(_raw(off))
                nv = slots * split
                i1 = ir.IntegerType.get_signless(1)
                live = [_raw(oks[t]) for t in range_constexpr(slots)]

                def load_all():
                    return [
                        rocdl.raw_ptr_buffer_load(
                            T.vec(2, T.i32),
                            wr,
                            offsets[sq],
                            _raw(fx.Int32(0)),
                            aux=ir.IntegerAttr.get(T.i32, 16),
                        )
                        for sq in range_constexpr(nv)
                    ]

                def all_tagged(vals):
                    good = None
                    for t in range_constexpr(slots):
                        slot_good = None
                        for q in range_constexpr(split):
                            tq = vector.extract(vals[t * split + q], [], [1])
                            eq = arith.cmpi(arith.CmpIPredicate.eq, tq, tag_v)
                            slot_good = eq if q == 0 else arith.andi(slot_good, eq)
                        if const_expr(t > 0):
                            slot_good = arith.ori(
                                slot_good,
                                arith.xori(live[t], _raw(arith.constant(1, type=i1))),
                            )
                        good = slot_good if t == 0 else arith.andi(good, slot_good)
                    return good

                first = load_all()
                vec_ty = T.vec(2, T.i32)
                loop = scf.WhileOp([vec_ty] * nv + [T.i32], first + [_raw(fx.Int32(0))])
                before = ir.Block.create_at_start(loop.before, [vec_ty] * nv + [T.i32])
                after = ir.Block.create_at_start(loop.after, [vec_ty] * nv + [T.i32])
                with ir.InsertionPoint(before):
                    vals = list(before.arguments)
                    waiting = arith.andi(
                        arith.xori(
                            all_tagged(vals[:nv]), _raw(arith.constant(1, type=i1))
                        ),
                        arith.cmpi(
                            arith.CmpIPredicate.slt,
                            vals[nv],
                            _raw(arith.constant(SPIN_LIMIT, type=T.i32)),
                        ),
                    )
                    scf.ConditionOp(waiting, vals)
                with ir.InsertionPoint(after):
                    count = after.arguments[nv]
                    rocdl.s_sleep(0)
                    scf.YieldOp(
                        load_all()
                        + [arith.addi(count, _raw(arith.constant(1, type=T.i32)))]
                    )
                for t in range_constexpr(slots):
                    total_s = None
                    for q in range_constexpr(split):
                        val = arith.bitcast(
                            T.f32, vector.extract(loop.results[t * split + q], [], [0])
                        )
                        total_s = val if q == 0 else arith.addf(total_s, val)
                    bits = arith.bitcast(T.i16, arith.truncf(T.bf16, total_s))
                    # A dead slot stores past the end of C, which the range check drops.
                    c_off = fx.Int32((rows[t] * n + cols[t]) * 2)
                    if const_expr(t > 0):
                        c_off = oks[t].select(c_off, fx.Int32(m * n * 2))
                    rocdl.raw_ptr_buffer_store(
                        bits,
                        cr,
                        _raw(c_off),
                        _raw(fx.Int32(0)),
                        aux=ir.IntegerAttr.get(T.i32, 0),
                    )
        elif const_expr(split > 1):
            # Each slice publishes its partials in fragment order, then sets its flag in
            # the tile's flag line to the dispatch tag; workgroups wait for every flag.
            wr = _resource(W, ws_bytes)
            sc1 = ir.IntegerAttr.get(T.i32, 16)
            tag_v = dispatch_tag()
            plane = (tile * split + part) * frag_groups
            # With a group per slice, slice owner(p) reduces group p from registers and
            # never publishes it; else with town each thread reduces the one it holds.
            own = rm * rn >= split
            share = (frag_groups + split - 1) // split
            town_on = town and not own
            if const_expr(town_on):
                assert share < threads and frag_groups % split == 0 and wm == 1
                lo = part * share
                p_own = (lo + (share - 1 + threads) - tid) // threads - 1
                g_own = p_own * threads + tid
                valid = (p_own >= 0) & (g_own >= lo)

            def owner(p):
                return p * split // (rm * rn)

            for i in range_constexpr(rm):
                if const_expr(i * 16 + 16 <= m):
                    live = fx.Int32(1) > fx.Int32(0)
                else:
                    live = i * 16 + lane // 16 * 4 < m
                for j in range_constexpr(rn):
                    off = fx.Int32((plane + (i * rn + j) * threads + tid) * 16)
                    pub = live
                    if const_expr(own):
                        pub = live & (part != owner(i * rn + j))
                    if const_expr(town_on):
                        off = (valid & (p_own == i * rn + j)).select(
                            fx.Int32(ws_bytes), off
                        )
                    if pub:
                        rocdl.raw_ptr_buffer_store(
                            _raw(acc[i * rn + j]),
                            wr,
                            _raw(off),
                            _raw(fx.Int32(0)),
                            aux=sc1,
                        )
            wait_tile(0)
            flag_off = plane_elems * 4 + tile * 128
            if tid == 0:
                rocdl.raw_ptr_buffer_store(
                    tag_v,
                    wr,
                    _raw(fx.Int32(flag_off + part * 4)),
                    _raw(fx.Int32(0)),
                    aux=sc1,
                )

            i1 = ir.IntegerType.get_signless(1)

            def flags_ready():
                good = None
                for h in range_constexpr((split + 3) // 4):
                    fv = rocdl.raw_ptr_buffer_load(
                        T.vec(4, T.i32),
                        wr,
                        _raw(fx.Int32(flag_off + h * 16)),
                        _raw(fx.Int32(0)),
                        aux=sc1,
                    )
                    for c in range_constexpr(min(4, split - h * 4)):
                        eq = arith.cmpi(
                            arith.CmpIPredicate.eq, vector.extract(fv, [], [c]), tag_v
                        )
                        good = eq if good is None else arith.andi(good, eq)
                return good

            loop = scf.WhileOp([i1, T.i32], [flags_ready(), _raw(fx.Int32(0))])
            before = ir.Block.create_at_start(loop.before, [i1, T.i32])
            after = ir.Block.create_at_start(loop.after, [i1, T.i32])
            with ir.InsertionPoint(before):
                ready, count = before.arguments
                waiting = arith.andi(
                    arith.xori(ready, _raw(arith.constant(1, type=i1))),
                    arith.cmpi(
                        arith.CmpIPredicate.slt,
                        count,
                        _raw(arith.constant(SPIN_LIMIT, type=T.i32)),
                    ),
                )
                scf.ConditionOp(waiting, [ready, count])
            with ir.InsertionPoint(after):
                rocdl.s_sleep(0)
                scf.YieldOp(
                    [flags_ready(), arith.addi(after.arguments[1], _raw(fx.Int32(1)))]
                )
            # The flag loads must complete before any partial is read.
            llvm.InlineAsmOp(
                None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True
            )
            rocdl.sched_barrier(0)
            cr = _resource(C, m * n * 2)
            tile_base = tile * split * frag_groups

            def store_rows(total, row0, col):
                for v in range_constexpr(4):
                    bits = arith.bitcast(
                        T.i16, arith.truncf(T.bf16, vector.extract(total, [], [v]))
                    )
                    if row0 + v < m:
                        rocdl.raw_ptr_buffer_store(
                            bits,
                            cr,
                            _raw(fx.Int32(((row0 + v) * n + col) * 2)),
                            _raw(fx.Int32(0)),
                            aux=ir.IntegerAttr.get(T.i32, 0),
                        )

            if const_expr(town_on):
                trow0 = mo + p_own // rn * 16 + lane // 16 * 4
                tcol = no + wave_n + p_own % rn * 16 + lane % 16
                if valid & (trow0 < m):
                    acc_own = _raw(acc[0])
                    for p in range_constexpr(1, rm * rn):
                        acc_own = arith.select(_raw(p_own == p), _raw(acc[p]), acc_own)
                    total = None
                    for q in range_constexpr(split):
                        mine = part == q
                        # Owned terms come from registers; their accesses fall past the
                        # workspace and are dropped.
                        off = fx.Int32((tile_base + q * frag_groups + g_own) * 16)
                        off = mine.select(fx.Int32(ws_bytes), off)
                        ld = rocdl.raw_ptr_buffer_load(
                            T.vec(4, T.f32),
                            wr,
                            _raw(off),
                            _raw(fx.Int32(0)),
                            aux=sc1,
                        )
                        val = arith.select(_raw(mine), acc_own, ld)
                        total = val if q == 0 else arith.addf(total, val)
                    store_rows(total, trow0, tcol)
            for p in range_constexpr(rm * rn if own else 0):
                o = owner(p)
                if part == o:
                    row0 = mo + p // rn * 16 + lane // 16 * 4
                    col = no + wave_n + p % rn * 16 + lane % 16
                    if row0 < m:
                        total = None
                        for q in range_constexpr(split):
                            if const_expr(q == o):
                                val = _raw(acc[p])
                            else:
                                val = rocdl.raw_ptr_buffer_load(
                                    T.vec(4, T.f32),
                                    wr,
                                    _raw(
                                        fx.Int32(
                                            (
                                                tile_base
                                                + q * frag_groups
                                                + p * threads
                                                + tid
                                            )
                                            * 16
                                        )
                                    ),
                                    _raw(fx.Int32(0)),
                                    aux=sc1,
                                )
                            total = val if q == 0 else arith.addf(total, val)
                        store_rows(total, row0, col)
            for t in range_constexpr(
                0 if own or town_on else (share + threads - 1) // threads
            ):
                idx = t * threads + tid
                g = part * share + idx
                p = g // threads
                src = g % threads
                fl = src % 64
                row0 = mo + p // rn * 16 + fl // 16 * 4
                col = no + (src // 64) % wn * (bn // wn) + p % rn * 16 + fl % 16
                ok = (g < frag_groups) & (row0 < m)
                if const_expr(share % threads != 0):
                    ok = ok & (idx < share)
                if ok:
                    total = None
                    for q in range_constexpr(split):
                        val = rocdl.raw_ptr_buffer_load(
                            T.vec(4, T.f32),
                            wr,
                            _raw(fx.Int32((tile_base + q * frag_groups + g) * 16)),
                            _raw(fx.Int32(0)),
                            aux=sc1,
                        )
                        total = val if q == 0 else arith.addf(total, val)
                    store_rows(total, row0, col)
        else:
            cr = _resource(C, m * n * 2)
            for i in range_constexpr(rm):
                row = mo + wave_m + i * 16 + lane % 16
                for j in range_constexpr(rn):
                    col = no + wave_n + j * 16 + lane // 16 * 4
                    packed = vector.bitcast(
                        T.vec(2, T.i32),
                        arith.truncf(T.vec(4, T.bf16), _raw(acc[i * rn + j])),
                    )
                    rocdl.raw_ptr_buffer_store(
                        packed,
                        cr,
                        _raw(fx.Int32((row * n + col) * 2)),
                        _raw(fx.Int32(0)),
                        aux=ir.IntegerAttr.get(T.i32, 0),
                    )

    grid = m_tiles * n_tiles * split

    @flyc.jit
    def launch(
        C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, W: fx.Pointer, stream: fx.Stream
    ):
        gemm_tile(C, A, B, W).launch(grid=(grid,), block=(threads,), stream=stream)

    return launch, ws_elems


@functools.cache
def _launcher(shape):
    m = shape[0]
    launch, ws_elems = _build(m, **{**_config(m), "fence": False})
    out = torch.empty((m, N_DIM), device="cuda", dtype=torch.bfloat16)
    a = torch.zeros((m, K_DIM), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((N_DIM, K_DIM), device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(ws_elems, device="cuda", dtype=torch.float32)
    compiled = flyc.compile(
        launch,
        _ptr(out, fx.BFloat16),
        _ptr(a, fx.BFloat16),
        _ptr(b, fx.BFloat16),
        _ptr(ws, fx.Float32),
        fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()
    return compiled, ws_elems


def run(*, a, b, trans_b, bias, out_dtype, out):
    compiled, ws_elems = _launcher(tuple(a.shape))
    ws = torch.empty(ws_elems, device=a.device, dtype=torch.float32)
    compiled(
        _ptr(out, fx.BFloat16),
        _ptr(a, fx.BFloat16),
        _ptr(b, fx.BFloat16),
        _ptr(ws, fx.Float32),
        fx.Stream(torch.cuda.current_stream(a.device).cuda_stream),
    )
