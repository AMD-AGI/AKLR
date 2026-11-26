"""BF16 GEMM ``out = a @ b.T`` for fixed n and k and small m, in one launch: waves split K, MFMA operands pack
real rows with K slices, and partials are folded in a fixed order so the result is bitwise reproducible."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

N_DIM = 512
K_DIM = 4096
WARP = 64
_RSRC_FLOAT32_FORMAT = (7 << 12) | (4 << 15)


def _rsrc(base_i64, nbytes):
    base_ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), as_ir_value(base_i64)).result
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base_ptr,
        arith.constant(0, type=T.i16),
        arith.constant(nbytes, type=T.i64),
        arith.constant(_RSRC_FLOAT32_FORMAT, type=T.i32),
    ).result


def _lds_ptr(base_i64, off_index):
    return llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"),
        as_ir_value(base_i64 + fx.Int64(arith.index_cast(T.i64, off_index))),
    ).result


def _ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


# m -> (TM, M-blocks, TN, waves, R): each MFMA operand holds R real rows times S = 16 // R K slices, so every
# loaded byte is real; only the diagonal D[i][j] with i % S == j % S holds valid partials.
_PTABLE = {
    1: (1, 1, 2, 2, 1),
    2: (2, 1, 2, 2, 2),
    4: (4, 1, 2, 2, 2),
    8: (4, 2, 4, 2, 4),
    16: (8, 2, 4, 2, 4),
    32: (8, 4, 8, 2, 4),
    64: (16, 4, 8, 2, 4),
}


@functools.cache
def _compile_packed(m: int, cfg=None):
    TM, MB, TN, W, R = cfg or _PTABLE[m]
    n, k = N_DIM, K_DIM
    THREADS = WARP * W
    S = 16 // R
    KWIN = S * 32
    KW = k // W
    NWIN = KW // KWIN
    assert NWIN * KWIN == KW and TM % R == 0 and TN % R == 0
    SUBM, SUBN = TM // R, TN // R
    NACC = SUBM * SUBN
    NB = n // TN
    GRID = NB * MB
    assert GRID % 8 == 0 or MB == 1
    assert m - (MB - 1) * TM == TM
    VEC = min(TN, 4)
    NCG = TN // VEC
    P = TM * TN * W  # (output, wave) pairs folded over the S slices
    NP_IT = (P + THREADS - 1) // THREADS
    N1 = W * NACC * WARP * 4
    N2 = P
    NAME = f"fly_n{n}k{k}_pk_m{m}_{TM}x{TN}x{MB}_W{W}_R{R}"

    @fx.struct
    class Red:
        red: fx.Array[fx.Float32, N1 + N2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        tid = fx.thread_idx.x
        wid = tid // WARP
        l = tid % WARP
        pid = fx.block_idx.x
        if const_expr(MB == 1):
            n_tile = pid
            m_blk = 0
        else:
            n_tile = (pid // (8 * MB)) * 8 + pid % 8
            m_blk = (pid // 8) % MB

        a_base = fx.Int64(fx.ptrtoint(A)) + fx.Int64(arith.index_cast(T.i64, fx.Index(m_blk) * (TM * k * 2)))
        b_base = fx.Int64(fx.ptrtoint(B)) + fx.Int64(arith.index_cast(T.i64, fx.Index(n_tile) * (TN * k * 2)))
        a_rsrc = _rsrc(a_base, TM * k * 2)
        b_rsrc = _rsrc(b_base, TN * k * 2)
        c_rsrc = _rsrc(fx.Int64(fx.ptrtoint(C)), m * n * 2)

        lr = l % 16
        g = l // 16
        q = lr // S
        sg = lr % S
        voff = arith.index_cast(
            T.i32, (fx.Index(q) * k + fx.Index(wid) * KW + fx.Index(g) * (S * 8) + fx.Index(sg) * 8) * 2
        )
        bv = [[None] * SUBN for _ in range(NWIN)]
        av = [[None] * SUBM for _ in range(NWIN)]
        for win in range_constexpr(NWIN):
            for sb in range_constexpr(SUBN):
                off = (
                    std_arith.AddIOp(voff, arith.constant(win * KWIN * 2, type=T.i32)).result if win else voff
                )
                bv[win][sb] = rocdl_d.RawPtrBufferLoadOp(
                    T.vec(8, T.bf16), b_rsrc, off, arith.constant(sb * R * k * 2, type=T.i32)
                ).result
        for win in range_constexpr(NWIN):
            for sa in range_constexpr(SUBM):
                off = (
                    std_arith.AddIOp(voff, arith.constant(win * KWIN * 2, type=T.i32)).result if win else voff
                )
                av[win][sa] = rocdl_d.RawPtrBufferLoadOp(
                    T.vec(8, T.bf16), a_rsrc, off, arith.constant(sa * R * k * 2, type=T.i32)
                ).result
        rocdl.sched_barrier(0)
        zero = arith.constant_vector(0.0, T.vec(4, T.f32))
        acc = [[zero] * SUBN for _ in range(SUBM)]
        for win in range_constexpr(NWIN):
            for sa in range_constexpr(SUBM):
                for sb in range_constexpr(SUBN):
                    acc[sa][sb] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [bv[win][sb], av[win][sa], acc[sa][sb], 0, 0, 0]
                    )

        lds = fx.SharedAllocator().allocate(Red)
        red_i64 = fx.Int64(fx.ptrtoint(lds.red.peek().ptr))
        for sa in range_constexpr(SUBM):
            for sb in range_constexpr(SUBN):
                idx = ((fx.Index(wid) * NACC + (sa * SUBN + sb)) * WARP + fx.Index(l)) * 16
                llvm.StoreOp(as_ir_value(acc[sa][sb]), _lds_ptr(red_i64, idx), alignment=16)
        gpu.barrier()

        # Stage 1: pair t = o * W + w sums its S slices in ascending order.
        for it in range_constexpr(NP_IT):
            t = fx.Index(tid) + it * THREADS
            ok1 = arith.cmpi(arith.CmpIPredicate.ult, t, fx.Index(P))
            if1 = scf.IfOp(as_ir_value(ok1), results_=[], has_else=False)
            with ir.InsertionPoint(if1.then_block):
                w = t % W
                o = t // W
                a_row = o // TN
                b_col = o % TN
                sa_ = a_row // R
                qj = a_row % R
                sb_ = b_col // R
                qi = b_col % R
                base = (w * NACC + sa_ * SUBN + sb_) * WARP
                s_ = None
                for sig in range_constexpr(S):
                    i = qi * S + sig
                    j = qj * S + sig
                    fidx = (base + j + (i // 4) * 16) * 4 + i % 4
                    v = llvm.LoadOp(T.f32, _lds_ptr(red_i64, fidx * 4), alignment=4).result
                    s_ = v if s_ is None else std_arith.AddFOp(s_, v).result
                llvm.StoreOp(s_, _lds_ptr(red_i64, (fx.Index(N1) + t) * 4), alignment=4)
                scf.YieldOp([])
        gpu.barrier()

        # Stage 2: thread (a_row, column group) sums waves in ascending order.
        ok2 = arith.cmpi(arith.CmpIPredicate.ult, fx.Index(tid), fx.Index(TM * NCG))
        if2 = scf.IfOp(as_ir_value(ok2), results_=[], has_else=False)
        with ir.InsertionPoint(if2.then_block):
            a_row = fx.Index(tid) // NCG
            cg = fx.Index(tid) % NCG
            vals = []
            for c in range_constexpr(VEC):
                o = a_row * TN + cg * VEC + c
                s_ = None
                for w in range_constexpr(W):
                    v = llvm.LoadOp(
                        T.f32, _lds_ptr(red_i64, (fx.Index(N1) + o * W + w) * 4), alignment=4
                    ).result
                    s_ = v if s_ is None else std_arith.AddFOp(s_, v).result
                vals.append(s_)
            fv = vector.FromElementsOp(T.vec(VEC, T.f32), vals).result
            outv = std_arith.TruncFOp(T.vec(VEC, T.bf16), fv).result
            row = fx.Index(m_blk) * TM + a_row
            coff = arith.index_cast(T.i32, (row * n + fx.Index(n_tile) * TN + cg * VEC) * 2)
            rocdl_d.RawPtrBufferStoreOp(outv, c_rsrc, coff, arith.constant(0, type=T.i32))
            scf.YieldOp([])

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm_kernel._func.__name__ = NAME
        gemm_kernel(C, A, B).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


@functools.cache
def _compile_m64(cfg=None):
    """Variant for the largest m: loads run D K windows ahead of the MFMAs, the S slices are summed in
    registers with quad DPP broadcasts, and the two waves meet in a small LDS buffer."""
    m = 64
    TM, MB, TN, W, R = cfg or _PTABLE[m]
    D = 10
    n, k = N_DIM, K_DIM
    THREADS = WARP * W
    S = 16 // R
    KWIN = S * 32
    KW = k // W
    NWIN = KW // KWIN
    SUBM, SUBN = TM // R, TN // R
    NACC = SUBM * SUBN
    NB = n // TN
    GRID = NB * MB
    NT = (NACC + 3) // 4
    N1 = WARP * NT
    NAME = f"fly_n{n}k{k}_pk_m{m}_{TM}x{TN}x{MB}_W{W}_R{R}_pq"

    @fx.struct
    class Red:
        red: fx.Array[fx.Float32, N1, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        tid = fx.thread_idx.x
        wid = tid // WARP
        l = tid % WARP
        pid = fx.block_idx.x
        n_tile = (pid // (8 * MB)) * 8 + pid % 8
        m_blk = (pid // 8) % MB

        a_base = fx.Int64(fx.ptrtoint(A)) + fx.Int64(arith.index_cast(T.i64, fx.Index(m_blk) * (TM * k * 2)))
        b_base = fx.Int64(fx.ptrtoint(B)) + fx.Int64(arith.index_cast(T.i64, fx.Index(n_tile) * (TN * k * 2)))
        a_rsrc = _rsrc(a_base, TM * k * 2)
        b_rsrc = _rsrc(b_base, TN * k * 2)
        c_rsrc = _rsrc(fx.Int64(fx.ptrtoint(C)), m * n * 2)

        lr = l % 16
        g = l // 16
        q = lr // S
        sg = lr % S
        voff = arith.index_cast(
            T.i32, (fx.Index(q) * k + fx.Index(wid) * KW + fx.Index(g) * (S * 8) + fx.Index(sg) * 8) * 2
        )
        bv = [[None] * SUBN for _ in range(NWIN)]
        av = [[None] * SUBM for _ in range(NWIN)]
        zero = arith.constant_vector(0.0, T.vec(4, T.f32))
        acc = [[zero] * SUBN for _ in range(SUBM)]

        # Odd M-blocks start half-way through the wave's K range and wrap, so M-blocks sharing a B tile read
        # different lines at any moment. One VGPR base per wrap side keeps the window offset an immediate.
        rot32 = arith.index_cast(T.i32, (fx.Index(m_blk) % 2) * (NWIN // 2))
        v1 = std_arith.AddIOp(
            voff, std_arith.MulIOp(rot32, arith.constant(KWIN * 2, type=T.i32)).result
        ).result
        v2 = std_arith.SubIOp(v1, arith.constant(NWIN * KWIN * 2, type=T.i32)).result
        wvo = []
        for win in range_constexpr(NWIN):
            wrap = std_arith.CmpIOp(
                std_arith.CmpIPredicate.sge, rot32, arith.constant(NWIN - win, type=T.i32)
            ).result
            base_ = std_arith.SelectOp(wrap, v2, v1).result
            wvo.append(
                std_arith.AddIOp(base_, arith.constant(win * KWIN * 2, type=T.i32)).result if win else base_
            )

        def issue_b(win):
            for sb in range_constexpr(SUBN):
                bv[win][sb] = rocdl_d.RawPtrBufferLoadOp(
                    T.vec(8, T.bf16), b_rsrc, wvo[win], arith.constant(sb * R * k * 2, type=T.i32)
                ).result

        def issue_a(win):
            for sa in range_constexpr(SUBM):
                av[win][sa] = rocdl_d.RawPtrBufferLoadOp(
                    T.vec(8, T.bf16), a_rsrc, wvo[win], arith.constant(sa * R * k * 2, type=T.i32)
                ).result

        def mma(win):
            for sa in range_constexpr(SUBM):
                for sb in range_constexpr(SUBN):
                    acc[sa][sb] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [bv[win][sb], av[win][sa], acc[sa][sb], 0, 0, 0]
                    )

        for win in range_constexpr(min(D, NWIN)):
            issue_b(win)
            issue_a(win)
        rocdl.sched_barrier(0)
        for win in range_constexpr(NWIN):
            if const_expr(win + D < NWIN):
                issue_b(win + D)
                issue_a(win + D)
            mma(win)
            rocdl.sched_barrier(0)

        lds = fx.SharedAllocator().allocate(Red)
        red_i64 = fx.Int64(fx.ptrtoint(lds.red.peek().ptr))

        # Lane 16*qi + 4*qj + sig holds D[4*qi + sig][4*qj + sig] in element sig: the S slices of one output
        # sit in one quad, element kk in lane kk, and every lane of the quad sums them in ascending order.
        sums = []
        for a in range_constexpr(NACC):
            v_ = as_ir_value(acc[a // SUBN][a % SUBN])
            s_ = None
            for kk in range_constexpr(4):
                e = vector.extract(v_, [], [kk])
                y = rocdl_d.update_dpp(T.f32, e, e, kk * 0x55, 0xF, 0xF, True)
                s_ = y if s_ is None else std_arith.AddFOp(s_, y).result
            sums.append(s_)
        sig = fx.Index(l) % 4
        sig32 = arith.index_cast(T.i32, sig)
        sel = []
        for t in range_constexpr(NT):
            v = sums[4 * t]
            for kk in range_constexpr(1, 4):
                c = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, sig32, arith.constant(kk, type=T.i32)).result
                v = std_arith.SelectOp(c, sums[4 * t + kk], v).result
            sel.append(v)
        lptr = _lds_ptr(red_i64, fx.Index(l) * (NT * 4))
        is1 = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(wid), fx.Index(1))
        ifw = scf.IfOp(as_ir_value(is1), results_=[], has_else=False)
        with ir.InsertionPoint(ifw.then_block):
            llvm.StoreOp(vector.FromElementsOp(T.vec(NT, T.f32), sel).result, lptr, alignment=4 * NT)
            scf.YieldOp([])
        gpu.barrier()
        is0 = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(wid), fx.Index(0))
        ifr = scf.IfOp(as_ir_value(is0), results_=[], has_else=False)
        with ir.InsertionPoint(ifr.then_block):
            other = llvm.LoadOp(T.vec(NT, T.f32), lptr, alignment=4 * NT).result
            qi = fx.Index(l) // 16
            qj = (fx.Index(l) % 16) // 4
            for t in range_constexpr(NT):
                o1 = vector.extract(other, [], [t])
                tot = std_arith.AddFOp(sel[t], o1).result  # wave 0 + wave 1
                a = sig + 4 * t
                sa = a // SUBN
                sb = a % SUBN
                row = fx.Index(m_blk) * TM + sa * R + qj
                col = fx.Index(n_tile) * TN + sb * R + qi
                coff = arith.index_cast(T.i32, (row * n + col) * 2)
                ov = std_arith.TruncFOp(T.bf16, tot).result
                rocdl_d.RawPtrBufferStoreOp(ov, c_rsrc, coff, arith.constant(0, type=T.i32))
            scf.YieldOp([])

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm_kernel._func.__name__ = NAME
        gemm_kernel(C, A, B).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


def _run_compiled(exe, *args):
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    try:
        # Preload the three 64-bit pointer arguments into SGPRs.
        cf = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 6}}](exe, *args)
        exe._cf = cf
    except Exception:
        try:
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass
        raise


def run(*, a, b, trans_b, bias, out_dtype, out):
    """out = a @ b.T for bf16 a (m, K_DIM) and b (N_DIM, K_DIM); an m with no tile plan uses torch."""
    m = a.shape[0]
    if m not in _PTABLE:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        return
    exe = _compile_m64() if m == 64 else _compile_packed(m)
    stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
    _run_compiled(exe, _ptr_arg(out), _ptr_arg(a), _ptr_arg(b), stream)


# ---- check variant: the delivered builders at a (TM, MB, TN, W, R) of the caller's -------------------------------
def make_run(cfg, packed=False):
    """A run() at the given (TM, MB, TN, W, R): m=64 takes the delivered m=64 path (loads 10 K windows ahead, and
    written for W=2 only) unless packed=True, every other m the packed path."""
    cfg = tuple(cfg)

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        m = a.shape[0]
        exe = _compile_m64(cfg) if m == 64 and not packed else _compile_packed(m, cfg)
        stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
        _run_compiled(exe, _ptr_arg(out), _ptr_arg(a), _ptr_arg(b), stream)

    return run_variant
