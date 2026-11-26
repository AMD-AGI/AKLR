"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T: A and B tiles stream into LDS by buffer-load
DMA over a multi-stage pipeline, MFMA accumulates in fp32 in one fixed order, and C leaves through LDS
or from registers. Tiles divide m and n exactly; m without a _CONFIGS row runs torch.matmul."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 3584
_K = 512

_NT = 2  # store cache bit nt: C is streamed out, not re-read
_SC1 = 16  # store cache bit sc1
_CPAD = 8  # C staging row pad (elements) against LDS bank conflicts
_XCDS = 8  # workgroups dispatch round-robin over the XCDs
_VMCNT_MAX = 63
_LDS_BYTES = 160 * 1024


def _kw(**kw):
    return types.MappingProxyType(kw)


# exact m -> _build knobs (documented at its signature); SCHED: LLVM's AMDGPU scheduler strategy
_CONFIGS = types.MappingProxyType(
    {
        256: _kw(
            BM=64,
            BN=64,
            WM=4,
            WN=1,
            STAGES=3,
            ASTG=3,
            BSTG=4,
            BK=128,
            GM=4,
            CAUX=_SC1,
            FPF=1,
            UNR=1,
            NOGUARD=1,
            KROT=1,
        ),
        512: _kw(
            BM=64,
            BN=128,
            WM=2,
            WN=2,
            STAGES=4,
            GM=4,
            CAUX=_SC1,
            FPF=1,
            UNR=1,
            NOGUARD=1,
            ROT=1,
            ROTJ=4,
            LSPL=1,
            KROT=1,
        ),
        1024: _kw(
            BM=128,
            BN=128,
            WM=2,
            WN=2,
            STAGES=3,
            GM=4,
            CAUX=_SC1,
            FPF=1,
            UNR=1,
            CDIR=1,
            CDOV=1,
            WMAP=2,
        ),
        2048: _kw(
            BM=128,
            BN=224,
            WM=4,
            WN=2,
            STAGES=3,
            GM=8,
            CAUX=_SC1,
            FPF=1,
            UNR=1,
            OVL=1,
            RF=1,
            SPRD=1,
            M0C=1,
            ODB=1,
            AGRD=0,
        ),
        4096: _kw(
            BM=256,
            BN=224,
            WM=4,
            WN=2,
            STAGES=2,
            ASTG=3,
            BSTG=2,
            GM=4,
            CAUX=_SC1,
            FPF=1,
            UNR=1,
            OVL=1,
            ODB=1,
        ),
    }
)


def _as_i32(v):
    if isinstance(v, int):
        return fx.arith.constant(v)
    v = fx.arith.unwrap(v)
    t = v.type
    if isinstance(t, ir.IntegerType):
        if t.width == 32:
            return v
        if t.width > 32:
            return std_arith.TruncIOp(T.i32, v).result
        return std_arith.ExtSIOp(T.i32, v).result
    return std_arith.IndexCastOp(T.i32, v).result


def _rsrc(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _bstore(data, rsrc, byte_off, aux):
    # check variant: the C store deleted; the data goes to an empty side-effect asm (a sink) instead
    from flydsl._mlir.dialects import llvm as _sink_llvm
    _sink_llvm.InlineAsmOp(None, [fx.arith.unwrap(data)], "; c-store sink $0", "v", has_side_effects=True)


def _bstore_deleted(data, rsrc, byte_off, aux):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data),
        rsrc,
        _as_i32(byte_off),
        fx.arith.constant(0),
        aux=ir.IntegerAttr.get(T.i32, aux),
    )


def _lds_ptr(addr_i64):
    v = fx.arith.unwrap(addr_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    i8 = ir.IntegerType.get_signless(8)
    if byte_offset is None:
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [int(static_byte_offset)], i8, None).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], i8, None).result


@functools.cache
def _launcher(m):
    kw = dict(_CONFIGS[m])
    # preload the kernel arguments into user SGPRs so the first DMA need not wait on them
    llvm_options = {"amdgpu-kernarg-preload-count": 16}
    sched = kw.pop("SCHED", None)
    if sched:
        llvm_options["amdgpu-sched-strategy"] = sched
    launch = _build(m, **kw)
    dev = torch.cuda.current_device()
    a = torch.empty((m, _K), dtype=torch.bfloat16, device=dev)
    b = torch.empty((_N, _K), dtype=torch.bfloat16, device=dev)
    c = torch.empty((m, _N), dtype=torch.bfloat16, device=dev)
    # static layouts: each tensor passes as a bare pointer, so all three preload into SGPRs
    # (a by-value layout struct ends the preloaded run after A's pointer)
    return flyc.compile[{"llvm_options": llvm_options}](
        launch,
        flyc.from_torch_tensor(a),
        flyc.from_torch_tensor(b),
        flyc.from_torch_tensor(c),
        fx.Stream(torch.cuda.current_stream(dev)),
    )


def _build(
    m,
    BM,
    BN,
    WM,  # wave grid
    WN,
    STAGES,
    BK=64,  # K slice depth
    CP=1,  # C store passes
    GM=0,  # tile rows grouped per XCD run
    CAUX=0,  # C store cache bits
    FPF=0,  # prefetch the next kk's fragments
    UNR=0,  # unrolled K loop
    DSP=0,  # refills issued inside compute
    PERS=1,  # tiles per workgroup
    OVL=0,  # last K slice stored one row group at a time via LDS staging in a freed stage
    NOGUARD=0,  # C store without a per-vector row branch
    CDIR=0,  # C stored from registers; B rows permuted on fill so a lane holds contiguous columns
    ROT=0,  # the last ROT row groups' last ROTJ last-kk MFMAs run after the next slice's barrier
    ROTJ=0,
    ASTG=None,  # A and B LDS ring depths (unrolled loop only)
    BSTG=None,
    CDOV=0,  # last K slice stored from registers one row group at a time
    WMAP=0,  # wave index runs over M first
    SPRD=0,  # A's refill loads go out SPRD at a time between the first kk's MFMA row groups
    RF=0,  # a slice's refill loads issue after its first fragment reads
    M0C=0,  # the load asm declares that it clobbers m0
    ODB=0,  # OVL alternates two C staging buffers, so a group's write needs no barrier
    LSPL=0,  # last slice lands B's first column half and A first, multiplies that half, then the rest
    AGRD=1,  # 0: A's row loads carry no row < m clamp (the tile divides m)
    KROT=0,  # workgroups on the upper half of the XCDs walk K from its middle slice
):
    n, k = _N, _K
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    assert MS * 16 * WM == BM and NS * 16 * WN == BN
    NF = MS * NS
    N_BLOCKS = n // BN
    assert N_BLOCKS * BN == n
    M_BLOCKS = (m + BM - 1) // BM
    TILES = M_BLOCKS * N_BLOCKS
    assert k % BK == 0
    LOOPS = k // BK
    assert LOOPS >= STAGES >= 2
    K_STEPS = BK // 32
    KV = BK // 8  # 16-byte vectors per LDS row
    A_CH = BM * KV
    B_CH = BN * KV
    A_DMA = (A_CH + THREADS - 1) // THREADS
    B_DMA = (B_CH + THREADS - 1) // THREADS
    for ch in (A_CH, B_CH):
        assert ch % 64 == 0 and ch >= THREADS
    A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // 64  # waves issuing the last pass
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // 64
    # vmcnt is per wave: wait on the fewest loads any wave issues per stage
    WAIT = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_DMA + B_DMA) < _VMCNT_MAX
    A_T, B_T = A_TAIL < WAVES, B_TAIL < WAVES
    TAILW = A_TAIL if A_T else B_TAIL  # waves below it issue one more load per stage
    EXACT = STAGES >= 3 and A_T != B_T
    C_XV = BN // 8
    CSTR = BN + _CPAD  # C staging row stride (elements)
    assert FPF or not DSP
    assert not ROT or (FPF and UNR and not DSP and ROT <= MS)
    # every stage barrier also drains LDS reads: no wave's fragment read of a stage may still be
    # in flight when another wave's refill of that stage is issued past the barrier
    LGK = " lgkmcnt(0)"
    NPAIR = NS // 2
    if CDIR:
        assert not OVL and PERS == 1 and m % BM == 0 and CP == 1
    assert not CDOV or (CDIR and UNR and FPF and not ROT and not DSP and K_STEPS == 2)

    ASTG = ASTG or STAGES
    BSTG = BSTG or STAGES
    ASYM = ASTG != BSTG
    if ASYM:
        assert UNR and not DSP and PERS == 1 and not ROT
        assert LOOPS >= max(ASTG, BSTG)
    AS_ELEMS = ASTG * BM * BK
    BS_ELEMS = BSTG * BN * BK
    SM = PERS > 1
    A_SSTR = (BM + BN) * BK if SM else BM * BK
    B_SSTR = (BM + BN) * BK if SM else BN * BK
    B_BASE = BM * BK if SM else AS_ELEMS
    GRID = TILES
    if SM:
        assert PERS == 2 and STAGES == 2 and not (GM or UNR)
        assert TILES % _XCDS == 0 and (TILES // PERS) % _XCDS == 0
        assert (LOOPS - 1) % STAGES == 1 and m % BM == 0
        GRID = TILES // PERS
        PCP = WM
        HO = PCP * ((BM // PCP) * BN // 8 // THREADS)  # fewest C stores any wave issues
        assert HO + (STAGES - 2) * (A_DMA + B_DMA) < _VMCNT_MAX
        assert (BM // PCP) * CSTR <= (BM + BN) * BK

    FIN = (LOOPS - 1) % STAGES  # stage the last slice reads
    FIN_A, FIN_B = (LOOPS - 1) % ASTG, (LOOPS - 1) % BSTG
    OG_ROWS = WM * 16
    OG_ELEMS = OG_ROWS * CSTR
    OVL_OFF = 0
    if OVL:
        assert not SM and CP == 1
        busy = [
            (FIN_A * BM * BK, (FIN_A + 1) * BM * BK),
            (B_BASE + FIN_B * BN * BK, B_BASE + (FIN_B + 1) * BN * BK),
        ]
        cands = [st * BM * BK for st in range(ASTG)] + [B_BASE + st * BN * BK for st in range(BSTG)]
        OVL_OFF = next(
            o
            for o in cands
            if o + OG_ELEMS <= AS_ELEMS + BS_ELEMS and all(o + OG_ELEMS <= lo or o >= hi for lo, hi in busy)
        )
        if ODB:
            used = busy + [(OVL_OFF, OVL_OFF + OG_ELEMS)]
            OVL_OFF2 = next(
                o
                for o in sorted([0] + [hi for _, hi in used])
                if all(o + OG_ELEMS <= lo or o >= hi for lo, hi in used)
            )
            OVL_END = max(OVL_OFF2 + OG_ELEMS, AS_ELEMS + BS_ELEMS)
    # per slice, each wave's count of loads issued after the slice's youngest (vmcnt retires in order)
    ASYM_WAITS = []
    if ASYM:
        a_cnt = [A_DMA - (A_T and w >= A_TAIL) for w in range(WAVES)]
        b_cnt = [B_DMA - (B_T and w >= B_TAIL) for w in range(WAVES)]
        issued = []
        for st in range(max(ASTG, BSTG) - 1):
            if st < BSTG - 1:
                issued.append(("B", st))
            if st < ASTG - 1:
                issued.append(("A", st))
        for it_ in range(LOOPS):
            pos = max(issued.index(("A", it_)), issued.index(("B", it_)))
            cnt = [
                sum((a_cnt if o_ == "A" else b_cnt)[w] for o_, _ in issued[pos + 1 :]) for w in range(WAVES)
            ]
            assert max(cnt) <= _VMCNT_MAX
            ASYM_WAITS.append(cnt)
            if it_ + BSTG - 1 < LOOPS:
                issued.append(("B", it_ + BSTG - 1))
            if it_ + ASTG - 1 < LOOPS:
                issued.append(("A", it_ + ASTG - 1))
    LS_B0, LS_B1 = [], []
    LS_J0, LS_J1 = list(range(NS // 2)), list(range(NS // 2, NS))
    if LSPL:
        assert UNR and FPF and not (ASYM or DSP or RF or SPRD or CDIR or CDOV or OVL or SM)
        assert A_TAIL == WAVES and B_TAIL == WAVES and STAGES >= 3
        rows_per = THREADS // KV
        for ii in range(B_DMA):
            js = {r % WARP_N // 16 for r in range(ii * rows_per, (ii + 1) * rows_per)}
            assert js <= set(LS_J0) or js <= set(LS_J1)
            (LS_B0 if js <= set(LS_J0) else LS_B1).append(ii)
    # the A/B pipeline and the C staging tile are live at disjoint times: one LDS array
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, BM // CP * CSTR)
    if ODB:
        assert OVL
        LDS_ELEMS = max(LDS_ELEMS, OVL_END)
    assert LDS_ELEMS * 2 <= _LDS_BYTES
    if GM:
        xq, xr = TILES // _XCDS, TILES % _XCDS
        seen = set()
        for b_ in range(TILES):
            x_ = b_ % _XCDS
            lg = x_ * xq + min(x_, xr) + b_ // _XCDS
            fm = lg // (GM * N_BLOCKS) * GM
            gs = min(GM, M_BLOCKS - fm)
            w_ = lg % (GM * N_BLOCKS)
            seen.add((fm + w_ % gs, w_ // gs))
        assert seen == {(i, j) for i in range(M_BLOCKS) for j in range(N_BLOCKS)}

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n3584_k512_hgemm(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(B_BASE)
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        if const_expr(SM):
            lg0 = bid % _XCDS * (TILES // _XCDS) + bid // _XCDS
            block_m = lg0 // N_BLOCKS
            block_n = lg0 % N_BLOCKS
        else:
            # give each XCD a contiguous run of tiles so its L2 sees shared A rows / B columns
            x_q, x_r = TILES // _XCDS, TILES % _XCDS
            fast_map = bool(GM) and x_r == 0 and M_BLOCKS % GM == 0
            if const_expr(fast_map):
                # every group is full and every XCD gets the same count: constant unsigned
                # divisors only, so the first DMA's address is ready sooner
                def u(op, a_, c_):
                    return op(a_, fx.arith.unwrap(fx.arith.constant(c_))).result

                b32 = _as_i32(bid)
                lg_ = std_arith.AddIOp(
                    u(std_arith.MulIOp, u(std_arith.AndIOp, b32, _XCDS - 1), x_q),
                    u(std_arith.ShRUIOp, b32, (_XCDS - 1).bit_length()),
                ).result
                grp = u(std_arith.DivUIOp, lg_, GM * N_BLOCKS)
                w_u = u(std_arith.RemUIOp, lg_, GM * N_BLOCKS)
                block_m = fx.Int32(
                    std_arith.AddIOp(u(std_arith.MulIOp, grp, GM), u(std_arith.RemUIOp, w_u, GM)).result
                )
                block_n = fx.Int32(u(std_arith.DivUIOp, w_u, GM))
            else:
                xcd = bid % _XCDS
                logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + bid // _XCDS
            if const_expr(fast_map):
                pass
            elif const_expr(GM):
                first_m = logical // (GM * N_BLOCKS) * GM
                gsz = arith.select(
                    first_m + GM <= fx.Int32(M_BLOCKS),
                    fx.Int32(GM),
                    fx.Int32(M_BLOCKS) - first_m,
                )
                w_g = logical % (GM * N_BLOCKS)
                block_m = first_m + w_g % gsz
                block_n = w_g // gsz
            else:
                block_m = logical // N_BLOCKS
                block_n = logical % N_BLOCKS
        m_off = block_m * BM
        n_off = block_n * BN

        # always zero, but a runtime K base: with constant-folded slice offsets the
        # compiler schedules the DMA address math slower
        k_base = _as_i32(fx.block_idx.y * k)

        rot = None
        if const_expr(KROT):
            # XCDs 4..7 start half the K range later: an XCD and the one 4 above it read the
            # same B panel, and their misses now stream different halves of each row
            assert LOOPS & (LOOPS - 1) == 0 and UNR and not SM
            rot = (fx.Int32(bid) & fx.Int32(_XCDS // 2)) * fx.Int32(LOOPS // 2) // fx.Int32(_XCDS // 2)

        def kpos(j, rev=False):
            if const_expr(rot is not None):
                assert not rev
                return k_base + _as_i32(((fx.Int32(j) + rot) & fx.Int32(LOOPS - 1)) * BK)
            if const_expr(rev):
                return k_base + _as_i32((fx.Int32(LOOPS - 1) - fx.Int32(j)) * BK)
            return k_base + _as_i32(fx.Int32(j) * BK)

        if const_expr(WMAP):
            wm_i = wid % WM
            wn_i = wid // WM
        else:
            wm_i = wid // WN
            wn_i = wid % WN
        warp_m = wm_i * WARP_M
        warp_n = wn_i * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF

        warp_offset = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16)))
        wid_s = None
        if const_expr(A_TAIL < WAVES or B_TAIL < WAVES):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt}){LGK}\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        def stage_barrier(nst):
            if const_expr(EXACT and nst > 0):
                # waves below TAILW issue one more load: each waits on exactly its own, in
                # one asm block whose uniform SCC branch does not split the scheduling region
                llvm.InlineAsmOp(
                    None,
                    [fx.arith.unwrap(_as_i32(wid_s))],
                    f"s_cmp_lt_u32 $0, {TAILW}\n\ts_cbranch_scc0 .Lew_lo${{:uid}}\n\t"
                    f"s_waitcnt vmcnt({nst * (WAIT + 1)}){LGK}\n\ts_branch .Lew_end${{:uid}}\n"
                    f".Lew_lo${{:uid}}:\n\ts_waitcnt vmcnt({nst * WAIT}){LGK}\n"
                    f".Lew_end${{:uid}}:\n\ts_barrier",
                    "s,~{scc}",
                    has_side_effects=True,
                )
            else:
                barrier(nst * WAIT)

        def wait_counts(cnt):
            # a per-wave count: uniform, or split once at a wave index into two values
            if const_expr(len(set(cnt)) == 1):
                barrier(cnt[0])
                return
            split = next(w for w in range(1, WAVES) if cnt[w] != cnt[0])
            if const_expr(
                all(c == cnt[0] for c in cnt[:split]) and all(c == cnt[split] for c in cnt[split:])
            ):
                llvm.InlineAsmOp(
                    None,
                    [fx.arith.unwrap(_as_i32(wid_s))],
                    f"s_cmp_lt_u32 $0, {split}\n\ts_cbranch_scc0 .Law_hi${{:uid}}\n\t"
                    f"s_waitcnt vmcnt({cnt[0]}){LGK}\n\ts_branch .Law_end${{:uid}}\n"
                    f".Law_hi${{:uid}}:\n\ts_waitcnt vmcnt({cnt[split]}){LGK}\n"
                    f".Law_end${{:uid}}:\n\ts_barrier",
                    "s,~{scc}",
                    has_side_effects=True,
                )
            else:
                barrier(min(cnt))

        def dma(rsrc, lds_ptr, goff):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s,~{m0}" if M0C else "s,v,s",
                has_side_effects=True,
            )

        def dma_tile(
            rsrc,
            lds_i64,
            sstr,
            row_off,
            row_lim,
            count,
            tail,
            k_off,
            stage,
            items,
            perm=False,
            order=None,  # issue only these load instructions, in this order
        ):
            lds_p = None
            p0 = None
            for ii in order if order is not None else range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                if const_expr(perm):
                    # LDS row t of a 32-row pair block takes global row
                    # 8 * (t % 16 // 4) + 4 * (t // 16) + t % 4 of that block
                    w_ = r % WARP_N
                    t_ = w_ % 32
                    pr = r - t_ + (t_ % 16 // 4) * 8 + t_ // 16 * 4 + t_ % 4
                    if const_expr(NPAIR * 32 < WARP_N):
                        pr = arith.select(w_ < NPAIR * 32, pr, r)
                    row = row_off + pr
                else:
                    row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = _as_i32(fx.Index(row) * fx.Index(k * 2)) + _as_i32(k_off * 2) + _as_i32(col_bytes)
                if const_expr(order is not None):
                    if const_expr(p0 is None):
                        base = lds_i64 + fx.Int64(
                            arith.index_cast(T.i64, fx.Index(stage) * fx.Index(sstr * 2))
                        )
                        p0 = _gep(_lds_ptr(base), warp_offset)
                    lds_p = _gep(p0, static_byte_offset=THREADS * 16 * ii) if ii else p0
                elif const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * fx.Index(sstr * 2)))
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                guarded = ii == count - 1 and tail < WAVES
                if const_expr(items is not None):
                    items.append(
                        (
                            lambda p_=lds_p, g_=goff, r_=rsrc: dma(r_, p_, g_),
                            tail if guarded else None,
                        )
                    )
                elif const_expr(guarded):
                    if wid_s < fx.Int32(tail):
                        dma(rsrc, lds_p, goff)
                else:
                    dma(rsrc, lds_p, goff)

        def dma_a(k_off, stage, mo, items=None):
            lim = None if SM or (not AGRD and m % BM == 0) else m
            dma_tile(a_rsrc, a_lds_i64, A_SSTR, mo, lim, A_DMA, A_TAIL, k_off, stage, items)

        def dma_b(k_off, stage, no, items=None, order=None):
            dma_tile(
                b_rsrc,
                b_lds_i64,
                B_SSTR,
                no,
                None,
                B_DMA,
                B_TAIL,
                k_off,
                stage,
                items,
                perm=bool(CDIR),
                order=order,
            )

        def issue_items(its):
            for fn_, tail_ in its:
                if const_expr(tail_ is not None):
                    if wid_s < fx.Int32(tail_):
                        fn_()
                else:
                    fn_()

        def lds_frag(base_ptr, sstr, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = fx.Int64(stage) * sstr + fx.Int64(row) * BK + fx.Int64(col_bytes // 2)
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def mma(a, b, acc):
            # swapped operands transpose the fragment: each lane holds a row's run of columns
            return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [b, a, acc, 0, 0, 0])

        def split_stage(stage):
            if const_expr(isinstance(stage, tuple)):
                return fx.Index(stage[0]), fx.Index(stage[1])
            s_ = fx.Index(stage)
            return s_, s_

        def flush(out, pending):
            for i_, j_, a_, b_ in pending:
                out[i_ * NS + j_] = mma(a_, b_, out[i_ * NS + j_])

        def rd_stage(sa, sb, kk):
            kcol = kk * 32 + frag_k
            b_fr = [
                lds_frag(b_lds_ptr, B_SSTR, sb, warp_n + j * 16 + frag_r, kcol) for j in range_constexpr(NS)
            ]
            a_fr = [
                lds_frag(a_lds_ptr, A_SSTR, sa, warp_m + i * 16 + frag_r, kcol) for i in range_constexpr(MS)
            ]
            return a_fr, b_fr

        def store_row(frags, mo, i):
            row = mo + warp_m + i * 16 + lane % 16
            for jp in range_constexpr(NPAIR):
                v0 = Vector(frags[i * NS + 2 * jp]).to(fx.BFloat16)
                v1 = Vector(frags[i * NS + 2 * jp + 1]).to(fx.BFloat16)
                v = v0.shuffle(v1, [0, 1, 2, 3, 4, 5, 6, 7])
                col = n_off + warp_n + jp * 32 + lane // 16 * 8
                _bstore(v, c_rsrc, (row * n + col) * 2, CAUX)
            if const_expr(NS % 2):
                v = Vector(frags[i * NS + NS - 1]).to(fx.BFloat16)
                col = n_off + warp_n + (NS - 1) * 16 + lane // 16 * 4
                _bstore(v, c_rsrc, (row * n + col) * 2, CAUX)

        def compute_dstore(stage, frags, mo):
            # last K slice by fragment row group, each group stored from registers CDOV - 1
            # groups later; each accumulator still takes kk = 0, 1 in order
            sa, sb = split_stage(stage)
            out = list(frags)
            fr = [rd_stage(sa, sb, kk) for kk in range_constexpr(K_STEPS)]
            dist = CDOV - 1
            rocdl.sched_barrier(0)
            for i in range_constexpr(MS):
                for kk in range_constexpr(K_STEPS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = mma(fr[kk][0][i], fr[kk][1][j], out[i * NS + j])
                rocdl.sched_barrier(0)
                if const_expr(i >= dist):
                    store_row(out, mo, i - dist)
                    rocdl.sched_barrier(0)
            for i in range_constexpr(MS - dist, MS):
                store_row(out, mo, i)

        def compute(stage, frags, items=None, pending=None, defer=False, spread=None, rfirst=False):
            # items: the stage's refill loads, issued after the first fragment reads; a
            # wave-guarded tail load goes last, as its branch would split the region
            sa, sb = split_stage(stage)
            out = list(frags)

            def rd(kk):
                return rd_stage(sa, sb, kk)

            if const_expr(FPF):
                na, nb = rd(0)
            if const_expr(pending):
                # the previous slice's deferred MFMAs cover this slice's first fragment reads
                rocdl.sched_barrier(0)
                flush(out, pending)
            nxt_pending = []
            for kk in range_constexpr(K_STEPS):
                if const_expr(FPF):
                    a_fr, b_fr = na, nb
                    if const_expr(items is not None and kk == 0):
                        if const_expr(rfirst):
                            rocdl.sched_barrier(0)
                            issue_items(items)
                            rocdl.sched_barrier(0)
                        else:
                            issue_items([x for x in items if x[1] is None])
                    if const_expr(kk + 1 < K_STEPS):
                        na, nb = rd(kk + 1)
                else:
                    a_fr, b_fr = rd(kk)
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        if const_expr(
                            defer and kk == K_STEPS - 1 and i >= MS - ROT and j >= NS - (ROTJ or NS)
                        ):
                            nxt_pending.append((i, j, a_fr[i], b_fr[j]))
                        else:
                            out[i * NS + j] = mma(a_fr[i], b_fr[j], out[i * NS + j])
                    if const_expr(spread is not None and kk == 0 and spread.get(i)):
                        rocdl.sched_barrier(0)
                        issue_items(spread[i])
                        rocdl.sched_barrier(0)
                if const_expr(items is not None and not rfirst):
                    rocdl.sched_barrier(0)
            if const_expr(items is not None and not rfirst and any(x[1] is not None for x in items)):
                issue_items([x for x in items if x[1] is not None])
                rocdl.sched_barrier(0)
            if const_expr(ROT):
                return out, nxt_pending
            return out

        def compute_split(stage, frags, pending):
            # the previous slice's deferred MFMAs run before the first wait; each accumulator
            # still takes the slices and kk = 0, 1 in order
            sa, sb = split_stage(stage)
            out = list(frags)
            if const_expr(pending):
                flush(out, pending)
                rocdl.sched_barrier(0)
            barrier(len(LS_B1))
            fr = [rd_stage(sa, sb, kk) for kk in range_constexpr(K_STEPS)]
            rocdl.sched_barrier(0)
            for kk in range_constexpr(K_STEPS):
                for i in range_constexpr(MS):
                    for j in LS_J0:
                        out[i * NS + j] = mma(fr[kk][0][i], fr[kk][1][j], out[i * NS + j])
            rocdl.sched_barrier(0)
            barrier(0)
            fr2 = [
                [
                    lds_frag(b_lds_ptr, B_SSTR, sb, warp_n + j * 16 + frag_r, kk * 32 + frag_k)
                    for j in range_constexpr(NS)
                ]
                for kk in range_constexpr(K_STEPS)
            ]
            rocdl.sched_barrier(0)
            for kk in range_constexpr(K_STEPS):
                for i in range_constexpr(MS):
                    for j in LS_J1:
                        out[i * NS + j] = mma(fr[kk][0][i], fr2[kk][j], out[i * NS + j])
            return out

        def compute_store(stage, frags, mo, pending=None):
            # last K slice by fragment row group: group i's C goes out while group i+1 multiplies;
            # each accumulator still takes kk = 0, 1 in order, so the bits do not change
            sa, sb = split_stage(stage)
            out = list(frags)
            c_ptr = a_lds_ptr + fx.Int64(OVL_OFF)
            G_CH = OG_ROWS * BN // 8
            G_VECS = (G_CH + THREADS - 1) // THREADS
            wrow = wm_i * 16 + lane % 16
            for i in range_constexpr(MS):
                for kk in range_constexpr(K_STEPS):
                    kcol = kk * 32 + frag_k
                    b_fr = [
                        lds_frag(b_lds_ptr, B_SSTR, sb, warp_n + j * 16 + frag_r, kcol)
                        for j in range_constexpr(NS)
                    ]
                    a_fr = lds_frag(a_lds_ptr, A_SSTR, sa, warp_m + i * 16 + frag_r, kcol)
                    rocdl.sched_barrier(0)
                    if const_expr(pending and i == 0 and kk == 0):
                        flush(out, pending)
                    for j in range_constexpr(NS):
                        out[i * NS + j] = mma(a_fr, b_fr[j], out[i * NS + j])
                if const_expr(ODB and i % 2 == 1):
                    c_ptr = a_lds_ptr + fx.Int64(OVL_OFF2)
                elif const_expr(ODB):
                    c_ptr = a_lds_ptr + fx.Int64(OVL_OFF)
                if const_expr(i > 0 and not ODB):
                    gpu.barrier()
                for j in range_constexpr(NS):
                    cast = Vector(out[i * NS + j]).to(fx.BFloat16)
                    col = warp_n + j * 16 + lane // 16 * 4
                    fx.ptr_store(cast, c_ptr + fx.Int64(wrow * CSTR + col))
                gpu.barrier()
                for v in range_constexpr(G_VECS):
                    g = THREADS * v + tid
                    r = g // C_XV
                    cc = g % C_XV * 8
                    row = mo + r // 16 * WARP_M + i * 16 + r % 16
                    if const_expr(v == G_VECS - 1 and G_CH % THREADS != 0):
                        row = arith.select(g < fx.Int32(G_CH), fx.Int32(row), fx.Int32(m))
                    if row < fx.Int32(m):
                        cv = fx.ptr_load(c_ptr + fx.Int64(r * CSTR + cc), result_type=bf16x8)
                        _bstore(cv, c_rsrc, (row * n + n_off + cc) * 2, CAUX)
                rocdl.sched_barrier(0)

        def make_spread(lst):
            if const_expr(not lst):
                return None
            sp = {}
            for q, x in enumerate(lst):
                sp.setdefault(min(q // SPRD, MS - 1), []).append(x)
            return sp

        def hot_loop_scheduler():
            for _ in range_constexpr(B_DMA + A_DMA):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(K_STEPS):
                for _ in range_constexpr(NS + MS):
                    rocdl.sched_dsrd(1)
                for _ in range_constexpr(MS):
                    rocdl.sched_mfma(NS)
            rocdl.sched_barrier(0)

        def mainloop(mo, no, prologue=True, nxt_tile=None, rev=False):
            if const_expr(ASYM):
                for st in range_constexpr(max(ASTG, BSTG) - 1):
                    if const_expr(st < BSTG - 1):
                        dma_b(kpos(st, rev), st, no)
                    if const_expr(st < ASTG - 1):
                        dma_a(kpos(st, rev), st, mo)
                rocdl.sched_barrier(0)
                frags = acc0
                for it in range_constexpr(LOOPS):
                    wait_counts(ASYM_WAITS[it])
                    jb, ja = it + BSTG - 1, it + ASTG - 1
                    its = [] if RF else None
                    alst = [] if SPRD else its
                    if const_expr(jb < LOOPS):
                        dma_b(kpos(jb), jb % BSTG, no, its)
                    if const_expr(ja < LOOPS):
                        dma_a(kpos(ja), ja % ASTG, mo, alst)
                    stg = (it % ASTG, it % BSTG)
                    if const_expr(OVL and it == LOOPS - 1):
                        compute_store(stg, frags, mo)
                        return None
                    if const_expr(CDOV and it == LOOPS - 1):
                        compute_dstore(stg, frags, mo)
                        return None
                    if const_expr(RF or SPRD):
                        frags = compute(
                            stg,
                            frags,
                            its if its else None,
                            spread=make_spread(alst) if SPRD else None,
                            rfirst=bool(RF),
                        )
                    else:
                        frags = compute(stg, frags)
                return frags
            if const_expr(prologue):
                for st in range_constexpr(STAGES - 1):
                    dma_b(kpos(st, rev), st, no)
                    dma_a(kpos(st, rev), st, mo)
                rocdl.sched_barrier(0)

            if const_expr(UNR):
                frags = acc0
                pend = None
                for it in range_constexpr(LOOPS):
                    its = None
                    if const_expr(it < LOOPS - (STAGES - 1)):
                        stage_barrier(STAGES - 2)
                        jn = it + STAGES - 1
                        if const_expr(DSP or RF):
                            its = []
                        alst = [] if SPRD else its
                        if const_expr(LSPL and jn == LOOPS - 1):
                            dma_b(kpos(jn), jn % STAGES, no, order=LS_B0)
                            dma_a(kpos(jn), jn % STAGES, mo)
                            dma_b(kpos(jn), jn % STAGES, no, order=LS_B1)
                        else:
                            dma_b(kpos(jn), jn % STAGES, no, its)
                            dma_a(kpos(jn), jn % STAGES, mo, alst)
                    elif const_expr(not (LSPL and it == LOOPS - 1)):
                        stage_barrier(LOOPS - 1 - it)
                    if const_expr(OVL and it == LOOPS - 1):
                        compute_store(it % STAGES, frags, mo, pend)
                        return None
                    if const_expr(CDOV and it == LOOPS - 1):
                        compute_dstore(it % STAGES, frags, mo)
                        return None
                    if const_expr(LSPL and it == LOOPS - 1):
                        return compute_split(it % STAGES, frags, pend)
                    if const_expr(ROT):
                        sp = make_spread(alst) if SPRD and it < LOOPS - (STAGES - 1) else None
                        frags, pend = compute(
                            it % STAGES,
                            frags,
                            its if its else None,
                            pend,
                            defer=it < LOOPS - 1,
                            spread=sp,
                            rfirst=bool(RF),
                        )
                    elif const_expr(RF or SPRD):
                        sp = make_spread(alst) if SPRD and it < LOOPS - (STAGES - 1) else None
                        frags = compute(
                            it % STAGES,
                            frags,
                            its if its else None,
                            spread=sp,
                            rfirst=bool(RF),
                        )
                    else:
                        frags = compute(it % STAGES, frags, its)
                return frags

            # a tile whose first slice was issued before the previous tile's C store waits past HO
            barrier((STAGES - 2) * WAIT + (0 if prologue else HO))
            init_state = [fx.Int32(0), arith.constant(0, index=True)] + acc0
            for _, state in range(0, LOOPS - (STAGES - 1), 1, init=init_state):
                k_offset = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                nxt = (cur + 1) % STAGES
                wst = (cur + STAGES - 1) % STAGES
                dma_b(kpos(k_offset + (STAGES - 1), rev), wst, no)
                dma_a(kpos(k_offset + (STAGES - 1), rev), wst, mo)
                new = compute(cur, frags)
                hot_loop_scheduler()
                barrier((STAGES - 2) * WAIT)
                results = yield [k_offset + fx.Int32(1), nxt] + new
            cur = fx.Index(results[1])
            m_frags = results[2:]
            for st in range_constexpr(STAGES - 1):
                if const_expr(st > 0):
                    barrier((STAGES - 2 - st) * WAIT)
                if const_expr(nxt_tile is not None):
                    dma_b(kpos(0, True), 0, nxt_tile[1])
                    dma_a(kpos(0, True), 0, nxt_tile[0])
                if const_expr(OVL and st == STAGES - 2):
                    compute_store(FIN, m_frags, mo)
                    return None
                m_frags = compute(cur, m_frags)
                cur = (cur + 1) % STAGES
            return m_frags

        def store_c(frags, mo, cp=CP, cbase=0):
            c_lds_ptr = a_lds_ptr + fx.Int64(cbase)
            PROWS = BM // cp  # C goes out in cp passes; wave rows split evenly
            C_CH_P = PROWS * BN // 8
            C_VECS_P = (C_CH_P + THREADS - 1) // THREADS
            assert WM % cp == 0 and C_CH_P % 64 == 0 and C_CH_P >= THREADS
            wid_c = None
            if const_expr(cp > 1):
                wid_c = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid // WN // (WM // cp))))

            def stage_frags(p):
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        cast = Vector(frags[i * NS + j]).to(fx.BFloat16)
                        row = warp_m - p * PROWS + i * 16 + lane % 16
                        col = warp_n + j * 16 + lane // 16 * 4
                        fx.ptr_store(cast, c_lds_ptr + fx.Int64(row * CSTR + col))

            for p in range_constexpr(cp):
                gpu.barrier()
                if const_expr(cp > 1):
                    if wid_c == fx.Int32(p):
                        stage_frags(p)
                else:
                    stage_frags(p)
                gpu.barrier()
                for i in range_constexpr(C_VECS_P):
                    g = THREADS * i + tid
                    r = g // C_XV
                    cc = g % C_XV * 8
                    row = mo + p * PROWS + r
                    if const_expr(i == C_VECS_P - 1 and C_CH_P % THREADS != 0):
                        row = arith.select(g < fx.Int32(C_CH_P), fx.Int32(row), fx.Int32(m))
                    if const_expr(NOGUARD):
                        # tiles divide m: only the tail vector can fall outside, and its row is
                        # pushed to m so the buffer store drops it (its LDS read stays in range)
                        v = fx.ptr_load(c_lds_ptr + fx.Int64(r * CSTR + cc), result_type=bf16x8)
                        _bstore(v, c_rsrc, (row * n + n_off + cc) * 2, CAUX)
                    else:
                        if row < fx.Int32(m):
                            vg = fx.ptr_load(c_lds_ptr + fx.Int64(r * CSTR + cc), result_type=bf16x8)
                            _bstore(vg, c_rsrc, (row * n + n_off + cc) * 2, CAUX)

        def store_direct(frags, mo):
            for i in range_constexpr(MS):
                row = mo + warp_m + i * 16 + lane % 16
                for jp in range_constexpr(NPAIR):
                    v0 = Vector(frags[i * NS + 2 * jp]).to(fx.BFloat16)
                    v1 = Vector(frags[i * NS + 2 * jp + 1]).to(fx.BFloat16)
                    v = v0.shuffle(v1, [0, 1, 2, 3, 4, 5, 6, 7])
                    col = n_off + warp_n + jp * 32 + lane // 16 * 8
                    _bstore(v, c_rsrc, (row * n + col) * 2, CAUX)
                if const_expr(NS % 2):
                    v = Vector(frags[i * NS + NS - 1]).to(fx.BFloat16)
                    col = n_off + warp_n + (NS - 1) * 16 + lane // 16 * 4
                    _bstore(v, c_rsrc, (row * n + col) * 2, CAUX)

        if const_expr(SM):
            lg1 = lg0 + TILES // PERS // _XCDS
            m_off1 = lg1 // N_BLOCKS * BM
            n_off1 = lg1 % N_BLOCKS * BN
            c_frags = mainloop(m_off, n_off, nxt_tile=(m_off1, n_off1))
            store_c(c_frags, m_off, PCP, A_SSTR)
            c_frags = mainloop(m_off1, n_off1, prologue=False, rev=True)
            store_c(c_frags, m_off1)
        else:
            c_frags = mainloop(m_off, n_off)
            if const_expr(CDIR and not CDOV):
                store_direct(c_frags, m_off)
            elif const_expr(not OVL and not CDOV):
                store_c(c_frags, m_off)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n3584_k512_hgemm(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    m = a.shape[0]
    if (
        trans_b
        and bias is None
        and m in _CONFIGS
        and a.dtype == b.dtype == out.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        _launcher(m)(a, b, out, fx.Stream(torch.cuda.current_stream(a.device)))
    else:
        torch.matmul(a, b.t() if trans_b else b, out=out)
