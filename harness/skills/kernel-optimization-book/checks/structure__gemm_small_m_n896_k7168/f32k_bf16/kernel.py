"""variant: bf16 output (FP32 sums rounded by trunc_f to 4 bf16 per lane, stored 8 B at (row*n+col)*2; tiles, K split,
ring, fold unchanged; only the m <= 1728 skw path; tiled.py (above 1728 rows) still writes fp32, so run rejects m > 1728).

BF16 GEMM with an FP32 output for A[M, K] @ B[N, K].T at N 896, K 7168 (an MoE router), M read at run time.

Up to 1728 rows: each workgroup owns a TM x TN output tile (MFMA tiles of 4 to 64 output columns over an
M-block of TME rows); its waves split K, each streaming its K lines of A and B through a private XOR-swizzled LDS ring
by buffer_load ... lds DMA, and fold their FP32 partials through LDS in wave order. Rows past M read zero and are not
stored. Above 1728 rows tiled.py's four-wave whole-K tile runs with M read at run time. M maps to one of a few tile
classes, each compiled once (warm_up builds them all)."""

import bisect
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from .tiled import compiled as _tiled

WARP = 64
# Largest MUBUF immediate offset that keeps 16 B alignment.
IMM_MAX = 4096 - 16
LDS_BYTES = 160 * 1024
# Past the end of every buffer here; its bit pattern is a float inline constant, so it needs no literal.
OOB_OFFSET = 0x40000000
N_, K_ = 896, 7168


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = as_ir_value(base_ptr)
    if byte_offset is None:
        dyn, const = [], [int(static_byte_offset)]
    else:
        off = as_ir_value(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = std_arith.IndexCastOp(T.i64, off).result
        if static_byte_offset != 0:
            c = std_arith.ConstantOp(off.type, ir.IntegerAttr.get(off.type, int(static_byte_offset))).result
            off = std_arith.AddIOp(off, c).result
        dyn, const = [off], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


def _rsrc(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


@functools.cache
def _build_skw(n, k, W, TN, R, TM=16, TME=None, ROT=0, XR=0):
    """W waves split K over one TM x TN output tile; each wave DMAs its K lines of B and A into an R-slot
    XOR-swizzled LDS ring. B is the MFMA A operand. M is a kernel argument: the grid has one workgroup per
    (M-block, N-tile), and A rows past M read zero (past num_records) and are not stored."""
    THREADS = WARP * W
    LINE = 64
    DMA_BYTES = WARP * 16
    FRAG_BYTES = 16 * LINE * 2
    A_BYTES = TM * LINE * 2
    FR = TM // 16
    NFR = max(1, TN // 16)
    # TME = 8 with TM = 16: an M-block takes 8 rows of A; MFMA columns 8-15 repeat them and are not stored. Any
    # other TME < TM: an M-block takes TME rows; the MFMA columns past them read slots no DMA writes, and are not
    # stored.
    if TME is None:
        TME = TM
    assert TME % 8 == 0 and 8 <= TME <= TM
    DUP8 = TME == 8 and TM == 16
    assert TN in (4, 8, 16, 32, 64) and k % (W * LINE) == 0 and n % TN == 0
    NB = n // TN
    assert not XR or NB % 2 == 0
    KW = k // W
    J = KW // LINE
    DA = TME // 8
    DB = max(1, TN // 8)
    DL = DA + DB
    LB = A_BYTES + DB * DMA_BYTES
    WAVE_BYTES = R * LB
    FRS = FR * NFR
    assert FRS * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    assert DL * (R - 1) <= 63 and R <= J

    @fx.struct
    class SkwStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, M: fx.Int32):
        m_rt = fx.Int32(M)
        a_rsrc = _rsrc(A, fx.Int64(m_rt) * (k * 2))
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, fx.Int64(m_rt) * (n * 2))

        lds = fx.SharedAllocator().allocate(SkwStorage)
        lds_base = fx.to_llvm_ptr(lds.ops.peek().ptr)

        tid = fx.thread_idx.x
        wid = tid // WARP
        lane = tid % WARP
        pid = fx.block_idx.x
        if const_expr(XR):
            # workgroup ids equal mod 8 share an XCD: XCD x takes a contiguous run of the tiles ordered by N half, then
            # M-block, then N tile in the half, so its resident set is a rectangle of A rows and B columns
            mb_rt = (m_rt + (TME - 1)) // TME
            tiles_rt = mb_rt * NB
            x_q, x_r = tiles_rt // 8, tiles_rt % 8
            xcd = pid % 8
            lg = xcd * x_q + (xcd < x_r).select(xcd, x_r) + pid // 8
            NH = NB // 2
            half = lg // (mb_rt * NH)
            rem = lg % (mb_rt * NH)
            n_tile = half * NH + rem % NH
            m0 = rem // NH * TME
        else:
            n_tile = pid % NB
            m0 = (pid // NB) * TME
        n0 = n_tile * TN

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = _gep(lds_base, wave_off)

        drow = lane // 8
        dchunk = (lane % 8) ^ drow
        k_lane = fx.Index(wid * KW + dchunk * 8)
        a_goff = [fx.Int32((fx.Index(m0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DA)]
        if const_expr(TN == 4):
            b_in = fx.Int32((fx.Index(n0 + drow) * k + k_lane) * 2)
            b_goff = [(fx.Index(drow) < TN).select(b_in, fx.Int32(OOB_OFFSET))]
        else:
            b_goff = [fx.Int32((fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DB)]

        def dma(rsrc, lds_ptr, goff, pre, imm=0, soff=None):
            operands = [lds_ptr, as_ir_value(goff), as_ir_value(rsrc)]
            if soff is not None:
                operands.append(as_ir_value(soff))
            llvm.InlineAsmOp(
                None,
                operands,
                f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, {'0' if soff is None else '$3'} "
                f"offen offset:{imm} sc0 lds",
                "s,v,s" if soff is None else "s,v,s,s",
                has_side_effects=True,
            )

        if const_expr(ROT != 0):
            # Start each workgroup's K walk at line pid * ROT (mod J) so neighbours read different lines.
            rot = fx.Int32((fx.Index(pid) * ROT) % J)

        def issue_line(jj, pre=""):
            sl = jj % R
            if const_expr(ROT != 0):
                line = rot + jj
                soff = (line >= J).select(line - J, line) * (LINE * 2)
            for d in range_constexpr(DL):
                is_a = d < DA
                dd = d if is_a else d - DA
                lds_off = sl * LB + (0 if is_a else A_BYTES) + dd * DMA_BYTES
                goff = (a_goff if is_a else b_goff)[dd]
                rsrc = a_rsrc if is_a else b_rsrc
                d_pre = pre if d == 0 else ""
                if const_expr(ROT != 0):
                    dma(rsrc, _gep(wave_ptr, static_byte_offset=lds_off), goff, d_pre, soff=soff)
                else:
                    imm = min(jj * LINE * 2, lds_off, IMM_MAX)
                    rest = jj * LINE * 2 - imm
                    if const_expr(rest != 0):
                        goff = goff + rest
                    dma(rsrc, _gep(wave_ptr, static_byte_offset=lds_off - imm), goff, d_pre, imm=imm)

        for jj in range_constexpr(R):
            issue_line(jj)

        lr = lane % 16
        g = lane // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        a_hi = 0 if DUP8 else (lr // 8) * DMA_BYTES
        a_ptr = [_gep(wave_ptr, arith.index_cast(T.i64, fx.Index(a_hi + sw[h]))) for h in range_constexpr(2)]
        b_hi = (lr // 8) * DMA_BYTES if TN >= 16 else 0
        b_ptr = [
            _gep(wave_ptr, arith.index_cast(T.i64, fx.Index(b_hi + sw[h] + A_BYTES)))
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(8, T.bf16)
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(FRS)]
        for jj in range_constexpr(J):
            issued = min(J, jj + R)
            fx.rocdl.s_waitcnt(vmcnt=DL * (issued - jj - 1))
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _gep(b_ptr[h], static_byte_offset=sl_off + nf * 2 * DMA_BYTES), alignment=16
                        ).result
                        for nf in range_constexpr(NFR)
                    ]
                )
                afs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _gep(a_ptr[h], static_byte_offset=sl_off + fr * FRAG_BYTES), alignment=16
                        ).result
                        for fr in range_constexpr(FR)
                    ]
                )
            if const_expr(jj + R < J):
                issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
            for h in range_constexpr(2):
                for fr in range_constexpr(FR):
                    for nf in range_constexpr(NFR):
                        f = fr * NFR + nf
                        acc[f] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [bfs[h][nf], afs[h][fr], as_ir_value(acc[f]), 0, 0, 0]
                        )

        def red_ptr(w, f):
            return _gep(lds_base, fx.Index(w) * WAVE_BYTES + f * WARP * 16 + fx.Index(lane) * 16)

        for f in range_constexpr(FRS):
            llvm.StoreOp(as_ir_value(acc[f]), red_ptr(wid, f), alignment=16)
        gpu.barrier()
        for f in range_constexpr(FRS):
            fr = f // NFR
            nf = f % NFR
            a_row = fx.Index(m0 + fr * 16 + lr)
            ok = fx.Index(wid) == f % W
            if const_expr(TN < 16):
                ok = ok & (fx.Index(g) < TN // 4)
            ok = ok & (fx.Int32(a_row) < m_rt)
            if const_expr(DUP8):
                ok = ok & (fx.Index(lr) < 8)
            elif const_expr(TME < (fr + 1) * 16):
                ok = ok & (fx.Index(fr * 16 + lr) < TME)
            if ok:
                s_ = llvm.LoadOp(T.vec(4, T.f32), red_ptr(0, f), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, f), alignment=16).result
                    s_ = arith.addf(s_, part)
                outi = vector.bitcast(T.vec(2, T.i32), arith.trunc_f(T.vec(4, T.bf16), s_))
                off = arith.index_cast(T.i32, (a_row * n + fx.Index(n0 + nf * 16 + g * 4)) * 2)
                rocdl.raw_ptr_buffer_store(
                    as_ir_value(outi), as_ir_value(c_rsrc), as_ir_value(off), arith.constant(0, type=T.i32)
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, M: fx.Int32, stream: fx.Stream):
        grid_x = (M + (TME - 1)) // TME * NB
        skw_kernel(A, B, C, M).launch(grid=(grid_x, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


# Preload kernel arguments into user SGPRs.
_COMPILE_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}

# (largest M of the class, (W, TN, R, TM, TME[, ROT, XR])): one dispatch round (at most 224-252 workgroups at the
# class's largest M) of 4- to 64-column tiles over M-blocks of TME rows, each workgroup streaming its B rows once per
# M-block; XR 1: each XCD takes a rectangle of the tiles.
_SKW_CLASSES = (
    (8, (4, 4, 8, 16, 8)),
    (16, (4, 8, 8, 16, 8)),
    (24, (8, 8, 6, 16, None)),
    (32, (4, 16, 8, 16, 8)),
    (64, (4, 16, 8, 16, 16)),
    (96, (4, 16, 6, 32, 24)),
    (128, (4, 16, 6, 32, 32)),
    (256, (4, 32, 4, 32, 32)),
    (320, (4, 32, 3, 48, 40)),
    (384, (4, 32, 3, 48, 48)),
    (504, (4, 32, 3, 64, 56)),
    (768, (4, 64, 2, 64, 48, 0, 1)),
    (896, (4, 64, 2, 64, 56, 0, 1)),
    (1152, (4, 64, 2, 64, 64, 0, 1)),
    (1280, (4, 64, 2, 80, 80, 0, 1)),
    (1728, (4, 64, 2, 96, 96, 0, 1)),
)

# (largest M of the class, tiled.py's four-wave tile), M read at run time: BM x BN tiles on at most one round of the
# CUs, K split four or two ways below 7169 rows (folded in the launch, in split order, by the split that arrives last;
# XMAP: each XCD runs one K slice of a contiguous run of tiles), one tile per workgroup above; A (A3), B (B3) or both
# stream through three-stage rings, and C stores go out with sc1.
_TILED_CLASSES = (
    (2048, dict(BM=128, BN=224, GROUP_N=4, SPLIT=4, B3=1, C_AUX=16, XMAP=1)),
    (2304, dict(BM=256, BN=128, GROUP_N=7, SPLIT=4, A3=1, C_AUX=16, XMAP=1)),
    (2560, dict(BM=160, BN=224, GROUP_N=4, SPLIT=4, B3=1, C_AUX=16, XMAP=1)),
    (2880, dict(BM=160, BN=128, GROUP_N=7, SPLIT=2, A3=1, B3=1, C_AUX=16, XMAP=1)),
    (3072, dict(BM=96, BN=224, GROUP_N=4, SPLIT=2, A3=1, B3=1, C_AUX=16, XMAP=1)),
    (3456, dict(BM=192, BN=128, GROUP_N=7, SPLIT=2, A3=1, C_AUX=16, XMAP=1)),
    (4096, dict(BM=128, BN=224, GROUP_N=4, SPLIT=2, A3=1, B3=1, C_AUX=16, XMAP=1)),
    (4608, dict(BM=256, BN=128, GROUP_N=7, SPLIT=2, A3=1, B3=1, C_AUX=16, XMAP=1)),
    (5120, dict(BM=160, BN=224, GROUP_N=4, SPLIT=2, A3=1, B3=1, C_AUX=16, XMAP=1)),
    (6144, dict(BM=192, BN=224, GROUP_N=4, SPLIT=2, A3=1, C_AUX=16, XMAP=1)),
    (7168, dict(BM=224, BN=224, GROUP_N=4, SPLIT=2, A3=1, C_AUX=16, XMAP=1)),
    (8192, dict(BM=128, BN=224, GROUP_N=4, A3=1, B3=1, C_AUX=16)),
    (10240, dict(BM=160, BN=224, GROUP_N=4, A3=1, B3=1, C_AUX=16)),
    (12288, dict(BM=192, BN=224, GROUP_N=4, A3=1, C_AUX=16)),
    (14336, dict(BM=224, BN=224, GROUP_N=4, A3=1, C_AUX=16)),
    (16384, dict(BM=256, BN=224, GROUP_N=4, A3=1, C_AUX=16)),
)

_BOUNDS = tuple(m_hi for m_hi, _ in _SKW_CLASSES) + tuple(m_hi for m_hi, _ in _TILED_CLASSES)
M_MAX = _BOUNDS[-1]

# every M from 1 to M_MAX reuses its class's one compiled kernel
RANGE_SAFE = True


@functools.cache
def _skw_class(i):
    m_hi, cfg = _SKW_CLASSES[i]
    launch = _build_skw(N_, K_, *cfg)
    dev = torch.cuda.current_device()
    a = torch.empty((m_hi, K_), dtype=torch.bfloat16, device=dev)
    b = torch.empty((N_, K_), dtype=torch.bfloat16, device=dev)
    c = torch.empty((m_hi, N_), dtype=torch.bfloat16, device=dev)
    return flyc.compile[_COMPILE_HINTS](launch, a, b, c, m_hi, fx.Stream(torch.cuda.current_stream(dev)))


@functools.cache
def _tiled_class(j):
    m_hi, cfg = _TILED_CLASSES[j]
    return _tiled(m_hi, N_, K_, RT=True, **cfg)


def warm_up(device):
    """Build every kernel variant an M from 1 to M_MAX can reach."""
    with torch.cuda.device(device):
        for i in range(len(_SKW_CLASSES)):
            _skw_class(i)
        for j in range(len(_TILED_CLASSES)):
            _tiled_class(j)


def run(*, a, b, trans_b, bias, out_dtype, out):
    m = a.shape[0]
    if not (
        trans_b
        and bias is None
        and tuple(b.shape) == (N_, K_)
        and a.shape[1] == K_
        and m <= M_MAX
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and m <= _SKW_CLASSES[-1][0]
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        # Every compute path is FlyDSL: inputs outside the contract this kernel serves are not computed here.
        raise NotImplementedError("FlyDSL bf16 GEMM: needs bf16 contiguous a (m <= 16384, 7168), b (896, 7168)")
    if m == 0:
        return
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    i = bisect.bisect_left(_BOUNDS, m)
    if i < len(_SKW_CLASSES):
        _skw_class(i)(a, b, out, m, stream)
        return
    fn, ws_numel = _tiled_class(i - len(_SKW_CLASSES))
    ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
    fn(a, b, out, ws, m, stream)
