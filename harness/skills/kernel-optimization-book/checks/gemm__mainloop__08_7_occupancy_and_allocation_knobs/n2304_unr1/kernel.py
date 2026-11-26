"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T: A and B tiles stream into LDS by
buffer-load DMA over a multi-stage pipeline, MFMA accumulates in fp32 in one fixed order and
C is staged through LDS. The largest m runs two tiles per persistent workgroup."""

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

_N = 2304
_K = 1536

_NT = 2  # store cache bit nt: C is streamed out, not re-read
_SC1 = 16  # store cache bit sc1
_CPAD = 8  # C staging row pad (elements) against LDS bank conflicts
_XCDS = 8  # workgroups dispatch round-robin over the XCDs
_VMCNT_MAX = 63
_LDS_BYTES = 160 * 1024


def _kw(**kw):
    return types.MappingProxyType(kw)


# m upper bound -> tile and warp grid; CP: C store passes, GM: grouped tile rows, FPF: fragment
# prefetch, UNR: unrolled K loop, DSP: refills inside compute, PERS: tiles per workgroup
_CONFIGS = types.MappingProxyType(
    {
        1024: _kw(
            BM=64, BN=128, WM=2, WN=4, STAGES=3, BK=128, GM=7, CAUX=_SC1, FPF=1, UNR=1
        ),
        4096: _kw(
            BM=144, BN=192, WM=3, WN=4, STAGES=3, GM=7, CAUX=_NT, FPF=1, UNR=1, DSP=1
        ),
        12288: _kw(
            BM=448, BN=192, WM=4, WN=2, STAGES=2, CP=2, CAUX=_SC1, SCHED="iterative-ilp"
        ),
        float("inf"): _kw(
            BM=256,
            BN=288,
            WM=4,
            WN=2,
            STAGES=2,
            CAUX=_SC1,
            PERS=2,
            SCHED="iterative-minreg",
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
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _bstore(data, rsrc, byte_off, aux):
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
        return llvm.GEPOp(
            base_ptr.type, base_ptr, [], [int(static_byte_offset)], i8, None
        ).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], i8, None).result


@functools.cache
def _launcher(m):
    kw = dict(_CONFIGS[min(bound for bound in _CONFIGS if m <= bound)])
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
    return flyc.compile[{"llvm_options": llvm_options}](
        launch, a, b, c, fx.Stream(torch.cuda.current_stream(dev))
    )


def _build(
    m, BM, BN, WM, WN, STAGES, BK=64, CP=1, GM=0, CAUX=0, FPF=0, UNR=0, DSP=0, PERS=1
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
    EXACT = STAGES >= 3 and A_TAIL < WAVES and B_TAIL == WAVES
    C_XV = BN // 8
    CSTR = BN + _CPAD  # C staging row stride (elements)
    assert FPF or not DSP

    AS_ELEMS = STAGES * BM * BK
    BS_ELEMS = STAGES * BN * BK
    # persistent: stage-major ring [stage][A | B] so a whole stage can hold C passes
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
        # tile 0's C goes out in PCP passes staged inside stage 1 while stage 0 loads tile 1
        PCP = WM
        HO = PCP * ((BM // PCP) * BN // 8 // THREADS)  # fewest C stores any wave issues
        assert HO + (STAGES - 2) * (A_DMA + B_DMA) < _VMCNT_MAX
        assert (BM // PCP) * CSTR <= (BM + BN) * BK

    # the A/B pipeline and the C staging tile are live at disjoint times: one LDS array
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, BM // CP * CSTR)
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
    def gemm_n2304_k1536_hgemm(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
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
            xcd = bid % _XCDS
            logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + bid // _XCDS
            if const_expr(GM):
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

        def kpos(j, rev=False):
            if const_expr(rev):
                return k_base + _as_i32((fx.Int32(LOOPS - 1) - fx.Int32(j)) * BK)
            return k_base + _as_i32(fx.Int32(j) * BK)

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF

        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16))
        )
        wid_s = None
        if const_expr(A_TAIL < WAVES or B_TAIL < WAVES):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        def stage_barrier(nst):
            if const_expr(EXACT and nst > 0):
                # waves below A_TAIL issue one more A load: each waits on exactly its own, in
                # one asm block whose uniform SCC branch does not split the scheduling region
                llvm.InlineAsmOp(
                    None,
                    [fx.arith.unwrap(_as_i32(wid_s))],
                    f"s_cmp_lt_u32 $0, {A_TAIL}\n\ts_cbranch_scc0 .Lew_lo${{:uid}}\n\t"
                    f"s_waitcnt vmcnt({nst * (WAIT + 1)})\n\ts_branch .Lew_end${{:uid}}\n"
                    f".Lew_lo${{:uid}}:\n\ts_waitcnt vmcnt({nst * WAIT})\n"
                    f".Lew_end${{:uid}}:\n\ts_barrier",
                    "s,~{scc}",
                    has_side_effects=True,
                )
            else:
                barrier(nst * WAIT)

        def dma(rsrc, lds_ptr, goff):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma_tile(
            rsrc, lds_i64, sstr, row_off, row_lim, count, tail, k_off, stage, items
        ):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(
                            arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)
                        ),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = (
                    _as_i32(fx.Index(row) * fx.Index(k * 2))
                    + _as_i32(k_off * 2)
                    + _as_i32(col_bytes)
                )
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(
                        arith.index_cast(T.i64, fx.Index(stage) * fx.Index(sstr * 2))
                    )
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
            lim = None if SM else m
            dma_tile(
                a_rsrc, a_lds_i64, A_SSTR, mo, lim, A_DMA, A_TAIL, k_off, stage, items
            )

        def dma_b(k_off, stage, no, items=None):
            dma_tile(
                b_rsrc, b_lds_i64, B_SSTR, no, None, B_DMA, B_TAIL, k_off, stage, items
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

        def compute(stage, frags, items=None):
            # items: the stage's refill loads, issued after the first fragment reads; a
            # wave-guarded tail load goes last, as its branch would split the region
            s = fx.Index(stage)
            out = list(frags)

            def rd(kk):
                kcol = kk * 32 + frag_k
                b_fr = [
                    lds_frag(b_lds_ptr, B_SSTR, s, warp_n + j * 16 + frag_r, kcol)
                    for j in range_constexpr(NS)
                ]
                a_fr = [
                    lds_frag(a_lds_ptr, A_SSTR, s, warp_m + i * 16 + frag_r, kcol)
                    for i in range_constexpr(MS)
                ]
                return a_fr, b_fr

            if const_expr(FPF):
                na, nb = rd(0)
            for kk in range_constexpr(K_STEPS):
                if const_expr(FPF):
                    a_fr, b_fr = na, nb
                    if const_expr(items is not None and kk == 0):
                        issue_items([x for x in items if x[1] is None])
                    if const_expr(kk + 1 < K_STEPS):
                        na, nb = rd(kk + 1)
                else:
                    a_fr, b_fr = rd(kk)
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = mma(a_fr[i], b_fr[j], out[i * NS + j])
                if const_expr(items is not None):
                    rocdl.sched_barrier(0)
            if const_expr(items is not None and any(x[1] is not None for x in items)):
                issue_items([x for x in items if x[1] is not None])
                rocdl.sched_barrier(0)
            return out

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
            # prologue=False: the first K slice was issued before the previous tile's drain
            if const_expr(prologue):
                for st in range_constexpr(STAGES - 1):
                    dma_b(kpos(st, rev), st, no)
                    dma_a(kpos(st, rev), st, mo)
                rocdl.sched_barrier(0)

            if const_expr(UNR):
                frags = acc0
                for it in range_constexpr(LOOPS):
                    its = None
                    if const_expr(it < LOOPS - (STAGES - 1)):
                        stage_barrier(STAGES - 2)
                        jn = it + STAGES - 1
                        if const_expr(DSP):
                            its = []
                        dma_b(kpos(jn), jn % STAGES, no, its)
                        dma_a(kpos(jn), jn % STAGES, mo, its)
                    else:
                        stage_barrier(LOOPS - 1 - it)
                    frags = compute(it % STAGES, frags, its)
                return frags

            # the wait for slice i sits at the bottom of iteration i - 1; a tile whose first
            # slice was issued before the previous tile's C store also waits past its HO stores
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
                wid_c = fx.Int32(
                    rocdl.readfirstlane(T.i32, _as_i32(wid // WN // (WM // cp)))
                )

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
                        row = arith.select(
                            g < fx.Int32(C_CH_P), fx.Int32(row), fx.Int32(m)
                        )
                    if row < fx.Int32(m):
                        v = fx.ptr_load(
                            c_lds_ptr + fx.Int64(r * CSTR + cc), result_type=bf16x8
                        )
                        _bstore(v, c_rsrc, (row * n + n_off + cc) * 2, CAUX)

        if const_expr(SM):
            lg1 = lg0 + TILES // PERS // _XCDS
            m_off1 = lg1 // N_BLOCKS * BM
            n_off1 = lg1 % N_BLOCKS * BN
            c_frags = mainloop(m_off, n_off, nxt_tile=(m_off1, n_off1))
            store_c(c_frags, m_off, PCP, A_SSTR)
            # tile 1 walks K in reverse: its first slices are the ones tile 0 just left in L2
            c_frags = mainloop(m_off1, n_off1, prologue=False, rev=True)
            store_c(c_frags, m_off1)
        else:
            store_c(mainloop(m_off, n_off), m_off)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n2304_k1536_hgemm(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n2304_k1536 expects trans_b=True and no bias")
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    _launcher(a.shape[0])(a, b, out, stream)


# check variant: the delivered configurations with the K loop fully unrolled (UNR=1) in every bucket that
# allows it (the persistent PERS=2 bucket asserts not UNR and is left as delivered)
_CONFIGS = types.MappingProxyType(
    {b: _kw(**{**dict(c), "UNR": 0 if c.get("PERS", 1) == 2 else 1}) for b, c in _CONFIGS.items()}
)
