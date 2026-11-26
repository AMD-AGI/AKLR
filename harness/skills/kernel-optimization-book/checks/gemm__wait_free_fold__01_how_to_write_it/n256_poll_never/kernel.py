"""FlyDSL bf16 GEMM out = a @ b.T (trans_b): each workgroup splits its tile's K over its waves, each with
a private LDS ring and no barrier in the K loop; larger m also split K over workgroups on different XCDs,
whose last arriver sums the partials. Every sum runs in a fixed order, so the result is deterministic."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _std_arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_d
from flydsl._mlir.dialects import scf as _scf
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith as _arith
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import as_ir_value as _irv

# Per m bucket: (BM, BN, BK) tile, XCD box of (m tile, n tile) indices, workgroups splitting a tile's K,
# and whether the A/B descriptors start at the tile's first rows so A and B share the lane DMA offsets.
_CONFIGS = {
    256: (16, 16, 128, (4, 8), 1, False),
    512: (32, 32, 128, (8, 4), 2, True),
    1024: (64, 64, 64, (8, 4), 4, False),
}
# Per m bucket: K-walk start rotation terms keyed on the in-box tile, so an XCD's reads spread over k.
_KROT = {
    256: (("n", 0, 3, 2), ("m", 0, 1, 2)),
    512: (("n", 0, 1, 2), ("m", 0, 1, 2)),
    1024: (("n", 0, 1, 2), ("m", 0, 1, 1), ("m", 1, 1, 1)),
}
_KW = 4  # waves per workgroup, each owning every _KW-th BK tile of the workgroup's K
_STAGES = 2  # LDS ring depth of each wave
_TPW = 64
_NUM_XCD = 8
_LDS_BYTES = 160 * 1024
_VMCNT_MAX = 63
_KST_BITS = 4  # bits per XCD in the packed K-walk start table
_SC1 = 16  # buffer aux bit: device-scope access, the K splits of a tile sit on different XCDs
_SLOT_BYTES = 128  # split-K counter slot of one tile
_WORD_BYTES = 8  # one i64 counter word per wave
_F32_BYTES = 4
_CNT_BITS = 4
# split-K counter word: (tag << _CNT_BITS) | arrivals, tag = a hash of this launch's dispatch id and queue address;
# a word holding another tag (stale, uninitialised, or this sentinel left by a last arriver) counts as no arrival.
_SENTINEL = -(1 << _CNT_BITS)
# odd multipliers of that hash: dispatch id * _H1 + queue address * _H2, whose low bits depend on every low bit of
# both, which makes a tag equal to a small integer an uninitialised word may hold, or to another queue's, improbable
_H1 = 0x9E3779B97F4A7C15 - (1 << 64)
_H2 = 0x632BE59BD9B4E019

# check variant knobs
_ORDER = "monotonic"
_XCHG = True
_SPIN_LIMIT = 1 << 12  # polls before a spinning split gives up and folds what it has
_FENCE = False
_ORD = getattr(_llvm.AtomicOrdering, _ORDER)
_ORD_F = _llvm.AtomicOrdering.monotonic if _ORDER == "monotonic" else _llvm.AtomicOrdering.acquire


def _pick_bucket(m: int):
    for key in sorted(_CONFIGS):
        if m <= key:
            return key
    return max(_CONFIGS)


def _rsrc_from_addr(addr_i64):
    """Raw buffer resource descriptor (max range) over a raw i64 address."""
    i32 = ir.IntegerType.get_signless(32)
    i16 = ir.IntegerType.get_signless(16)
    i64 = ir.IntegerType.get_signless(64)
    base = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _irv(addr_i64)).result
    flags = _std_arith.ConstantOp(i32, ir.IntegerAttr.get(i32, (7 << 12) | (4 << 15))).result
    stride = _std_arith.ConstantOp(i16, ir.IntegerAttr.get(i16, 0)).result
    nrec = _std_arith.ConstantOp(i64, ir.IntegerAttr.get(i64, 0xFFFFFFFF)).result
    return _rocdl_d.MakeBufferRsrcOp(ir.Type.parse("!llvm.ptr<8>"), base, stride, nrec, flags).result


def _shr(x, n):
    return fx.Int32(_std_arith.ShRUIOp(_irv(fx.Int32(x)), _irv(fx.Int32(n))).result)


def _log2(v):
    assert v > 0 and v & (v - 1) == 0, v
    return v.bit_length() - 1


def _i64c(v):
    t = ir.IntegerType.get_signless(64)
    return _std_arith.ConstantOp(t, ir.IntegerAttr.get(t, v)).result


def _aux(v):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), v)


def _rotate(kst, lm, lnn, krot, k_tiles):
    """kst advanced by sum(((l_axis >> shift) & mask) * mul) tiles, mod k_tiles."""
    assert sum(t[2] * t[3] for t in krot) < k_tiles
    for axis, r_sh, r_msk, r_mul in krot:
        v = lm if axis == "m" else lnn
        kst = kst + (_shr(v, r_sh) & r_msk) * r_mul
    return (kst >= k_tiles).select(kst - k_tiles, kst)


def _arrive(slot_ptr, tag, ks_n):
    """Count this workgroup in on the tile's counter word and return the new arrival count. Each failed
    compare-exchange means another workgroup changed the word, so ks_n + 1 attempts always suffice."""
    i64 = ir.IntegerType.get_signless(64)
    i1 = ir.IntegerType.get_signless(1)
    cnt_bits = _i64c(_CNT_BITS)
    tag_hi = _std_arith.ShLIOp(tag, cnt_bits).result

    def attempt(i, exp):
        same = _std_arith.CmpIOp(
            _std_arith.CmpIPredicate.eq, _std_arith.ShRUIOp(exp, cnt_bits).result, tag
        ).result
        new = _std_arith.SelectOp(
            same, _std_arith.AddIOp(exp, _i64c(1)).result, _std_arith.OrIOp(tag_hi, _i64c(1)).result
        ).result
        res = _llvm.AtomicCmpXchgOp(
            slot_ptr,
            exp,
            new,
            _ORD,
            _ORD_F,
            syncscope="agent",
        ).result
        prev = _llvm.ExtractValueOp(i64, res, [0]).result
        ok = _llvm.ExtractValueOp(i1, res, [1]).result
        if i == ks_n:
            return new
        nok = _std_arith.XOrIOp(ok, _std_arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 1)).result).result
        ifop = _scf.IfOp(nok, [i64], has_else=True)
        with ir.InsertionPoint(ifop.then_block):
            # the word already holds this launch's tag: one add counts in (the last arriver resets it)
            cur = _std_arith.CmpIOp(
                _std_arith.CmpIPredicate.eq, _std_arith.ShRUIOp(prev, cnt_bits).result, tag
            ).result
            ifa = _scf.IfOp(cur, [i64], has_else=True)
            with ir.InsertionPoint(ifa.then_block):
                o = _llvm.AtomicRMWOp(
                    _llvm.AtomicBinOp.add,
                    slot_ptr,
                    _i64c(1),
                    _ORD,
                    syncscope="agent",
                ).result
                _scf.YieldOp([_std_arith.AddIOp(o, _i64c(1)).result])
            with ir.InsertionPoint(ifa.else_block):
                _scf.YieldOp([attempt(i + 1, prev)])
            _scf.YieldOp([ifa.results[0]])

        with ir.InsertionPoint(ifop.else_block):
            _scf.YieldOp([new])
        return ifop.results[0]

    new = attempt(0, _i64c(_SENTINEL))
    return _std_arith.AndIOp(new, _i64c((1 << _CNT_BITS) - 1)).result


@functools.lru_cache(maxsize=None)
def _build(M, N, K, BM, BN, BK, BOX, KS, REBASE, KROT):
    STAGES, KW, TPW = _STAGES, _KW, _TPW
    threads = TPW * KW
    k_tiles = (K // KS // KW) // BK
    m_tiles = M // BM
    n_tiles = N // BN
    assert M % BM == 0 and N % BN == 0 and K % (KS * KW * BK) == 0
    assert BM % 16 == 0 and BN % 16 == 0 and BK in (64, 128)
    assert BK == 128 or not REBASE
    CPR = BK // 8  # 16-byte chunks per LDS row
    LA = BM * BK // 8 // TPW
    LB = BN * BK // 8 // TPW
    assert LA * TPW * 8 == BM * BK and LB * TPW * 8 == BN * BK
    assert STAGES >= 2 and k_tiles >= STAGES
    assert (STAGES - 1) * (LA + LB) <= _VMCNT_MAX
    assert KW * STAGES * (BM + BN) * BK * 2 <= _LDS_BYTES
    MR = BM // 16
    NR = BN // 16
    KR = BK // 32
    A_STAGE = BM * BK
    B_STAGE = BN * BK
    WAIT = LA + LB
    K2 = K * 2
    QUAD_B = 16 * K2  # rows read by four rebased loads

    xb_m, xb_n = BOX
    nb_m = m_tiles // xb_m
    nb_n = n_tiles // xb_n
    assert m_tiles % xb_m == 0 and n_tiles % xb_n == 0 and nb_m * nb_n * KS == _NUM_XCD
    NBX = nb_m * nb_n  # XCDs per K split
    l_xm, l_xn, l_nbm = _log2(xb_m), _log2(xb_n), _log2(nb_m)
    # XCDs sharing an operand band start their K walks at different tiles (the walk wraps around K)
    kst_tab = [
        ((xi // nb_m) % nb_n * (k_tiles // nb_n) + xi % nb_m * (k_tiles // nb_m)) % k_tiles
        for xi in range(_NUM_XCD)
    ]
    assert all(v < 1 << _KST_BITS for v in kst_tab)
    KST_PACK = sum(v << (_KST_BITS * i) for i, v in enumerate(kst_tab))
    if KST_PACK >= 1 << 31:
        KST_PACK -= 1 << 32

    @fx.struct
    class _Smem:
        a_lds: fx.Array[fx.BFloat16, KW * STAGES * A_STAGE, 16]
        b_lds: fx.Array[fx.BFloat16, KW * STAGES * B_STAGE, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_kernel(A: fx.Int64, B: fx.Int64, C: fx.Int64, W: fx.Int64):
        tid_wg = fx.Int32(fx.thread_idx.x)
        lane = tid_wg & (TPW - 1)
        kw_u = fx.Int32(_rocdl.readfirstlane(_T.i32, _irv(_shr(tid_wg, _log2(TPW)))))

        pid_hw = fx.Int32(fx.block_idx.x)
        # check control: the poll reads an unused word (never this launch's tag), so every split gives up and folds
        # check arm: split-major dispatch order, a workgroup's partner is half the grid away
        half_g = (m_tiles * n_tiles * KS) // 2
        s_hw = _shr(pid_hw, _log2(half_g))
        r_hw = pid_hw & (half_g - 1)
        pid = (_shr(r_hw, 2) << 3) | (s_hw << 2) | (r_hw & 3)
        xcd_i = pid & (_NUM_XCD - 1)
        loc = _shr(pid, _log2(_NUM_XCD))
        lm = loc & (xb_m - 1)
        lnn = _shr(loc, l_xm) & (xb_n - 1)
        xcd_b = (xcd_i & (NBX - 1)) if KS > 1 else xcd_i
        bid_x = ((xcd_b & (nb_m - 1)) << l_xm) | lm
        bid_y = (_shr(xcd_b, l_nbm) << l_xn) | lnn
        kst = _shr(fx.Int32(KST_PACK), xcd_i << _log2(_KST_BITS)) & ((1 << _KST_BITS) - 1)
        kst = _rotate(kst, lm, lnn, KROT, k_tiles)
        rsrc_a = _rsrc_from_addr(A + fx.Int64(bid_x * (BM * K2)) if REBASE else A)
        rsrc_b = _rsrc_from_addr(B + fx.Int64(bid_y * (BN * K2)) if REBASE else B)
        rsrc_c = _rsrc_from_addr(C)

        lds = fx.SharedAllocator().allocate(_Smem)
        a_ptr = lds.a_lds.peek().ptr
        b_ptr = lds.b_lds.peek().ptr
        a_i64 = fx.Int64(fx.ptrtoint(a_ptr))
        b_i64 = fx.Int64(fx.ptrtoint(b_ptr))

        kw_a = fx.Int64(kw_u * (STAGES * A_STAGE))
        kw_b = fx.Int64(kw_u * (STAGES * B_STAGE))

        def _swz(r):
            # XOR key of LDS row r; half-width rows pair up in one bank window and share a key
            return (r if BK == 128 else _shr(r, 1)) & (CPR - 1)

        def _src_offsets(nloads, row0):
            offs = []
            for j in fx.range_constexpr(nloads):
                c = lane + j * TPW
                r = _shr(c, _log2(CPR))
                q = (c & (CPR - 1)) ^ _swz(r)
                offs.append((r + row0) * K2 + q * 16)
            return offs

        def _rebased_offsets(nloads):
            # load j reads row lk + 4j, chunk (lr ^ lk) ^ 4(j & 3) of the rebased rows; the row
            # step of every fourth load rides in the soffset of issue_tile
            lk0 = _shr(lane, 4)
            lane_base = lk0 * K2 + (((lane & 15) ^ lk0) << 4)
            src_q = [lane_base] + [(lane_base ^ (j << 6)) + j * 4 * K2 for j in range(1, 4)]
            return [src_q[j & 3] for j in range(nloads)]

        if fx.const_expr(REBASE):
            src_b, src_a = _rebased_offsets(LB), _rebased_offsets(LA)
        else:
            src_b, src_a = _src_offsets(LB, bid_y * BN), _src_offsets(LA, bid_x * BM)

        def _dma(rsrc, voff, lds_addr_i64, koff_bytes):
            lds_p = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _irv(lds_addr_i64)).result
            _llvm.InlineAsmOp(
                None,
                [lds_p, _irv(voff), rsrc, _irv(koff_bytes)],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen lds",
                "s,v,s,s",
                has_side_effects=True,
            )

        def issue_tile(koff_bytes, stage):
            st = fx.Int64(stage)
            a_base = a_i64 + (kw_a + st * A_STAGE) * 2
            b_base = b_i64 + (kw_b + st * B_STAGE) * 2
            ks = [
                koff_bytes + h * QUAD_B if REBASE and h else koff_bytes for h in range((max(LA, LB) + 3) // 4)
            ]
            jobs_b = [(rsrc_b, src_b[j], b_base + j * TPW * 16, ks[j >> 2]) for j in range(LB)]
            jobs_a = [(rsrc_a, src_a[j], a_base + j * TPW * 16, ks[j >> 2]) for j in range(LA)]
            for job in jobs_a + jobs_b:
                _dma(*job)

        def wait(vmcnt):
            _llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_waitcnt lgkmcnt(0)",
                "",
                has_side_effects=True,
            )

        kb0 = kw_u * (BK * 2)
        ks_i = _shr(xcd_i, _log2(NBX)) if KS > 1 else None
        kb0 = kb0 + ks_i * (K // KS * 2) if KS > 1 else kb0

        def koff_of(i, first=False):
            x = i + kst
            x = x if first else (x >= k_tiles).select(x - k_tiles, x)
            return kb0 + x * (KW * BK * 2)

        for s in fx.range_constexpr(STAGES - 1):
            issue_tile(koff_of(fx.Int32(s), first=s == 0), s)  # kst < k_tiles: no wrap at first
        _rocdl.sched_barrier(0)

        lr = lane & 15
        lk = _shr(lane, 4)
        offs = [fx.Int64(lr * BK + ((lk + 4 * kk) ^ _swz(lr)) * 8) for kk in range(KR)]
        vec_ty = fx.Vector.make_type(8, fx.BFloat16)

        def load_frags(sa, sb, kk):
            bf = []
            for n in fx.range_constexpr(NR):
                bf.append(fx.ptr_load(b_ptr + (sb + offs[kk] + n * 16 * BK), result_type=vec_ty))
            af = []
            for m in fx.range_constexpr(MR):
                af.append(fx.ptr_load(a_ptr + (sa + offs[kk] + m * 16 * BK), result_type=vec_ty))
            return af, bf

        def compute_tile(stage, cs):
            st = fx.Int64(stage)
            sa = kw_a + st * A_STAGE
            sb = kw_b + st * B_STAGE
            cs = list(cs)
            frags = [load_frags(sa, sb, kk) for kk in range(KR)]
            _rocdl.sched_barrier(0)  # every ds_read of the tile ahead of its first MFMA
            for kk in fx.range_constexpr(KR):
                af, bf = frags[kk]
                for m in fx.range_constexpr(MR):
                    for n in fx.range_constexpr(NR):
                        cs[m * NR + n] = _rocdl.mfma_f32_16x16x32_bf16(
                            _T.vec(4, _T.f32), [af[m], bf[n], cs[m * NR + n], 0, 0, 0]
                        )
            return cs

        acc0 = _arith.constant_vector(0.0, _T.vec(4, _T.f32))
        c_frags = [acc0] * (MR * NR)

        init_state = [fx.Int32(0), _arith.constant(0, index=True)] + c_frags
        for _t, state in range(0, k_tiles - (STAGES - 1), 1, init=init_state):
            ti = fx.Int32(state[0])
            cur = fx.Index(state[1])
            cs = state[2:]
            nxt = (cur + 1) % STAGES
            wr = (cur + STAGES - 1) % STAGES
            # refill the stage the previous tile read once its ds_reads retired, then wait for tile `cur`
            _llvm.InlineAsmOp(None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True)
            issue_tile(koff_of(ti + (STAGES - 1)), wr)
            _llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({(STAGES - 1) * WAIT})",
                "~{memory}",
                has_side_effects=True,
            )
            cs_new = compute_tile(cur, cs)
            results = yield [ti + 1, nxt] + cs_new
        cur = fx.Index(results[1])
        cs = results[2:]
        for s in fx.range_constexpr(STAGES - 1):
            wait((STAGES - 2 - s) * WAIT)
            cs = compute_tile(cur, cs)
            cur = (cur + 1) % STAGES

        NF = MR * NR
        RS = BN + 4  # padded f32 row stride of the row-major fold tile
        FSTR = STAGES * A_STAGE if BM * RS * 4 <= STAGES * A_STAGE * 2 else BM * RS * 2
        assert FSTR <= STAGES * (A_STAGE + B_STAGE)  # per-wave fold tile, may run on into b_lds
        if fx.const_expr(KS > 1):
            if fx.const_expr(FSTR > STAGES * A_STAGE):
                # the fold tile runs past this wave's ring into the next wave's (wave KW - 1 into b_lds), which
                # may still be in its barrier-free K loop: every wave finishes its K loop before any stores over it
                _llvm.InlineAsmOp(
                    None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "~{memory}", has_side_effects=True
                )
            kw_f = fx.Int64(kw_u * FSTR)
            lq4 = _shr(lane, 4) * 4
            lc = lane & 15
            for i in fx.range_constexpr(NF):
                e0 = (lq4 + (i // NR) * 16) * RS + lc + (i % NR) * 16
                for s_ in fx.range_constexpr(4):
                    v_ = _vector.extract(_irv(cs[i]), [], [s_])
                    fx.ptr_store(v_, a_ptr + (kw_f + fx.Int64((e0 + s_ * RS) * 2)))
        else:
            assert NF * TPW * 8 <= STAGES * A_STAGE
            lane64 = fx.Int64(lane)
            for i in fx.range_constexpr(NF):
                fx.ptr_store(cs[i], a_ptr + (kw_a + (lane64 + i * TPW) * 8))
        _llvm.InlineAsmOp(None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "~{memory}", has_side_effects=True)
        if fx.const_expr(KS > 1):
            # every workgroup writes its f32 tile partial; the last of the tile's KS to arrive sums them
            E4 = BM * BN // 4  # 4-column groups of the tile
            assert E4 % threads == 0 and BN % 4 == 0
            NP = E4 // threads
            TILE_B = BM * BN * _F32_BYTES
            tile_id = bid_x * n_tiles + bid_y
            rsrc_w = _rsrc_from_addr(W)
            pbase = _SLOT_BYTES * n_tiles * m_tiles + tile_id * (KS * TILE_B)
            v4 = _T.vec(4, _T.f32)
            rcs = []
            own = []
            for p in fx.range_constexpr(NP):
                lin = tid_wg + p * threads
                row = _shr(lin, _log2(BN // 4))
                col0 = (lin & (BN // 4 - 1)) * 4
                rcs.append((row, col0))
                roff = (row * RS + col0) * 2
                vf = _irv(fx.ptr_load(a_ptr + fx.Int64(roff), result_type=v4))
                for q in fx.range_constexpr(1, KW):
                    vf = _arith.addf(vf, _irv(fx.ptr_load(a_ptr + fx.Int64(roff + q * FSTR), result_type=v4)))
                own.append(vf)
                _rocdl_d.raw_ptr_buffer_store(
                    vf,
                    rsrc_w,
                    _irv(pbase + ks_i * TILE_B + (row * BN + col0) * _F32_BYTES),
                    _irv(fx.Int32(0)),
                    aux=_aux(_SC1),
                )
            i64t = ir.IntegerType.get_signless(64)
            i32t = ir.IntegerType.get_signless(32)

            def _exchange(slot_off):
                """Exchange this launch's tag into the counter word at W + slot_off; i1: arrived last."""
                did = _llvm.call_intrinsic(i64t, "llvm.amdgcn.dispatch.id", [], [], [])
                qp = _llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
                qi = _llvm.PtrToIntOp(i64t, qp).result
                mix = _std_arith.AddIOp(
                    _std_arith.MulIOp(did, _i64c(_H1)).result, _std_arith.MulIOp(qi, _i64c(_H2)).result
                ).result
                tag = _std_arith.AndIOp(mix, _i64c((1 << (63 - _CNT_BITS)) - 1)).result
                slot_addr = _irv(W + fx.Int64(slot_off))
                slot_ptr = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), slot_addr).result
                if fx.const_expr(KS == 2 and _XCHG):
                    # the word ends up holding this tag, so exactly one of the pair reads it back; that
                    # one leaves the sentinel once its partner has exchanged, so nothing races the reset
                    old = _llvm.AtomicRMWOp(
                        _llvm.AtomicBinOp.xchg,
                        slot_ptr,
                        tag,
                        _ORD,
                        syncscope="agent",
                    ).result
                    last = _std_arith.CmpIOp(_std_arith.CmpIPredicate.eq, old, tag).result
                    ifr = _scf.IfOp(last, [], has_else=False)
                    with ir.InsertionPoint(ifr.then_block):
                        _llvm.AtomicRMWOp(
                            _llvm.AtomicBinOp.xchg,
                            slot_ptr,
                            _i64c(_SENTINEL),
                            _ORD,
                            syncscope="agent",
                        )
                        _scf.YieldOp([])
                else:
                    cnt = _arrive(slot_ptr, tag, KS)
                    last = _std_arith.CmpIOp(_std_arith.CmpIPredicate.eq, cnt, _i64c(KS)).result
                    done = _std_arith.OrIOp(_std_arith.ShLIOp(tag, _i64c(_CNT_BITS)).result, _i64c(KS)).result
                    _llvm.AtomicCmpXchgOp(
                        slot_ptr,
                        done,
                        _i64c(_SENTINEL),
                        _ORD,
                        _ORD_F,
                        syncscope="agent",
                    )
                return last


            def _spin_arrive(tile_off, kw):
                """Check arm, NOT wait-free: publish this launch's tag in this wave's word, then poll the partner
                split's word until it holds the tag, giving up after _SPIN_LIMIT polls; returns i1: this is the owner split 0, which folds."""
                did = _llvm.call_intrinsic(i64t, "llvm.amdgcn.dispatch.id", [], [], [])
                qp = _llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
                qi = _llvm.PtrToIntOp(i64t, qp).result
                mix = _std_arith.AddIOp(
                    _std_arith.MulIOp(did, _i64c(_H1)).result, _std_arith.MulIOp(qi, _i64c(_H2)).result
                ).result
                tag = _std_arith.AndIOp(mix, _i64c((1 << (63 - _CNT_BITS)) - 1)).result
                own_off = tile_off + ks_i * 64 + kw * _WORD_BYTES
                par_off = tile_off + 120 + kw * 0
                own_ptr = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), _irv(W + fx.Int64(own_off))).result
                par_ptr = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), _irv(W + fx.Int64(par_off))).result
                _llvm.AtomicRMWOp(
                    _llvm.AtomicBinOp.xchg, own_ptr, tag, _llvm.AtomicOrdering.monotonic, syncscope="agent"
                )
                loop = _scf.WhileOp([i64t, i32t], [_i64c(_SENTINEL), _irv(fx.Int32(0))])
                before = loop.before.blocks.append(i64t, i32t)
                with ir.InsertionPoint(before):
                    v, it = before.arguments
                    ne = _std_arith.CmpIOp(_std_arith.CmpIPredicate.ne, v, tag).result
                    lt = _std_arith.CmpIOp(_std_arith.CmpIPredicate.slt, it, _irv(fx.Int32(_SPIN_LIMIT))).result
                    _scf.ConditionOp(_std_arith.AndIOp(ne, lt).result, [v, it])
                after = loop.after.blocks.append(i64t, i32t)
                with ir.InsertionPoint(after):
                    _llvm.InlineAsmOp(None, [], "s_sleep 1", "", has_side_effects=True)
                    nv = _llvm.AtomicRMWOp(
                        _llvm.AtomicBinOp.add, par_ptr, _i64c(0), _llvm.AtomicOrdering.monotonic, syncscope="agent"
                    ).result
                    _scf.YieldOp([nv, _std_arith.AddIOp(after.arguments[1], _irv(fx.Int32(1))).result])
                return _irv(ks_i == fx.Int32(0))  # the owner (split 0) folds once it has seen the tag or given up

            if fx.const_expr(KS == 2 and _XCHG):
                # wave w of both K halves covers the same elements, so each wave pairs with its partner
                # on its own counter word once its own partial stores are acknowledged
                _llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True)
                ifw = _scf.IfOp(_irv(lane == fx.Int32(0)), [i32t], has_else=True)
                with ir.InsertionPoint(ifw.then_block):
                    last = _spin_arrive(tile_id * _SLOT_BYTES, kw_u)  # check arm: both splits publish and poll, split 0 folds
                    _scf.YieldOp([_std_arith.ExtUIOp(i32t, last).result])
                with ir.InsertionPoint(ifw.else_block):
                    _scf.YieldOp([_irv(fx.Int32(0))])
                flag_v = fx.Int32(_rocdl.readfirstlane(_T.i32, ifw.results[0]))
            else:
                _llvm.InlineAsmOp(
                    None, [], "s_waitcnt vmcnt(0)\n\ts_barrier", "~{memory}", has_side_effects=True
                )
                flag_ptr = b_ptr
                if0 = _scf.IfOp(_irv(tid_wg == fx.Int32(0)), [], has_else=False)
                with ir.InsertionPoint(if0.then_block):
                    last = _exchange(tile_id * _SLOT_BYTES)
                    flag = _std_arith.ExtUIOp(i32t, last).result
                    fx.ptr_store(fx.Int32(flag), flag_ptr)
                    _scf.YieldOp([])
                _llvm.InlineAsmOp(
                    None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "~{memory}", has_side_effects=True
                )
                flag_v = fx.Int32(fx.ptr_load(flag_ptr, result_type=_T.i32))
            if1 = _scf.IfOp(_irv(flag_v != fx.Int32(0)), [], has_else=False)
            with ir.InsertionPoint(if1.then_block):
                loads = []  # every partner load issued before any sum or store
                for p in fx.range_constexpr(NP):
                    row, col0 = rcs[p]
                    eo = (row * BN + col0) * _F32_BYTES
                    parts = [1 - ks_i] if KS == 2 else range(KS)
                    loads.append(
                        [
                            _rocdl_d.raw_ptr_buffer_load(
                                v4,
                                rsrc_w,
                                _irv(pbase + q * TILE_B + eo),
                                _irv(fx.Int32(0)),
                                aux=_aux(_SC1),
                            )
                            for q in parts
                        ]
                    )
                for p in fx.range_constexpr(NP):
                    row, col0 = rcs[p]
                    if fx.const_expr(KS == 2):
                        # own partial kept in registers; f32 add commutes, so this is p0 + p1 exactly
                        vf = _arith.addf(own[p], loads[p][0])
                    else:
                        vf = loads[p][0]
                        for q in fx.range_constexpr(1, KS):
                            vf = _arith.addf(vf, loads[p][q])
                    vb = _arith.truncf(_T.vec(4, _T.bf16), vf)
                    packed = _llvm.BitcastOp(ir.IntegerType.get_signless(64), _irv(vb)).result
                    goff = ((bid_x * BM + row) * N + bid_y * BN + col0) * 2
                    _rocdl_d.raw_ptr_buffer_store(
                        packed, rsrc_c, _irv(goff), _irv(fx.Int32(0)), aux=_aux(_SC1)
                    )
                _scf.YieldOp([])
        else:
            # each thread folds G consecutive columns of one tile row; accumulator element (r, cc) of
            # fragment i sits in lane 16*(r//4)+cc, slot r%4
            G = BM * BN // threads
            assert G in (1, 2, 4) and G * threads == BM * BN
            TPR = BN // G  # threads per tile row
            row = _shr(tid_wg, _log2(TPR))
            col0 = (tid_wg & (TPR - 1)) * G
            fi = _shr(row, 4) * NR + _shr(col0, 4)
            ln = _shr(row & 15, 2) * 16 + (col0 & 15)
            eoff = (fi * TPW + ln) * 8 + (row & 3) * 2  # bf16 units
            vals = []
            for g in fx.range_constexpr(G):
                acc = _irv(fx.ptr_load(a_ptr + fx.Int64(eoff + g * 8), result_type=_T.f32))
                for q in fx.range_constexpr(1, KW):
                    acc = _arith.addf(
                        acc,
                        _irv(
                            fx.ptr_load(
                                a_ptr + fx.Int64(eoff + (q * STAGES * A_STAGE + g * 8)),
                                result_type=_T.f32,
                            )
                        ),
                    )
                vals.append(acc)
            vf = _vector.from_elements(_T.vec(G, _T.f32), [_irv(v) for v in vals])
            vb = _arith.truncf(_T.vec(G, _T.bf16), vf)
            packed = _llvm.BitcastOp(ir.IntegerType.get_signless(16 * G), _irv(vb)).result
            goff = ((bid_x * BM + row) * N + bid_y * BN + col0) * 2
            _rocdl_d.raw_ptr_buffer_store(packed, rsrc_c, _irv(goff), _irv(fx.Int32(0)), aux=_aux(0))

    @flyc.jit
    def launch(A: fx.Int64, B: fx.Int64, C: fx.Int64, W: fx.Int64, stream: fx.Stream):
        gemm_kernel(A, B, C, W).launch(
            grid=(m_tiles * n_tiles * KS, 1, 1), block=(threads, 1, 1), stream=stream
        )

    # the data pointers ride in preloaded SGPRs, so the first DMA does not wait on a kernarg load;
    # FlyDSL exposes this backend option only through the compile hints
    launch.compile_hints["llvm_options"] = {"amdgpu-kernarg-preload-count": 16}
    return launch


@functools.cache
def _launch_for(M: int, N: int, K: int):
    bucket = _pick_bucket(M)
    BM, BN, BK, box, ks, rebase = _CONFIGS[bucket]
    tiles = (M // BM) * (N // BN)
    ws_bytes = (_SLOT_BYTES + ks * BM * BN * _F32_BYTES) * tiles if ks > 1 else 0
    return _build(M, N, K, BM, BN, BK, box, ks, rebase, _KROT[bucket]), BM, ws_bytes


def run(*, a, b, trans_b, bias, out_dtype, out):
    """out = a @ b.T for bf16 a: [M, K] and b: [N, K] (trans_b)."""
    launch, BM, ws_bytes = _launch_for(a.shape[0], b.shape[0], a.shape[1])
    assert a.shape[0] % BM == 0
    assert a.is_contiguous() and b.is_contiguous() and out.is_contiguous()
    # split-K scratch: partials and tagged arrival counters, contents undefined
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=a.device) if ws_bytes else None
    launch(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        ws.data_ptr() if ws_bytes else 0,
        torch.cuda.current_stream(a.device).cuda_stream,
    )
