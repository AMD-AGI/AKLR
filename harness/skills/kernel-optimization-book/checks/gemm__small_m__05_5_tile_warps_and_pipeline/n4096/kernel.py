"""Skinny-m BF16 NT GEMM ``out = a @ b.T`` in FlyDSL: each workgroup streams one column band of ``b`` once through
LDS DMA rings and sums its waves' K partials in a fixed order, so the result is bitwise reproducible."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, vector
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

_N = 4096
_K = 2048
_XCD_BITS = 3
_XCDS = 1 << _XCD_BITS
_LDS_BYTES = 160 * 1024


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _resource(ptr, nbytes, byte_offset=None):
    addr = fx.Int64(fx.ptrtoint(ptr))
    if byte_offset is not None:
        addr = addr + fx.Int64(byte_offset)
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _raw(addr)).result
    size = arith.constant(nbytes, type=T.i64) if isinstance(nbytes, int) else fx.Int64(nbytes)
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base,
        _raw(arith.constant(0, type=T.i16)),
        _raw(size),
        _raw(arith.constant((7 << 12) | (4 << 15), type=T.i32)),
    ).result


def _ptr(tensor, dtype):
    return from_c_void_p(dtype, tensor.data_ptr(), assumed_align=16)


def _config(m):
    """Tuned (BN, BK, waves, A stages, K-tile stagger, M parts, wave layout (wm, wn, wk), B stages, fragment hoist)
    for one m; the grid fills every CU once. A is an L2 hit and B comes cold from HBM, so each has its own ring depth."""
    if m <= 16:
        return 16, 256, 4, 8, (3, 1), 1, (1, 1, 4), 8, False
    if m <= 32:
        return 32, 128, 4, 16, (1, 2), 2, (1, 2, 2), 6, False
    if m <= 64:
        return 32, 128, 4, 4, (5, 2), 2, (2, 2, 1), 14, True
    return 32, 128, 4, 4, (5, 2), 2, (2, 2, 1), 11, True


@functools.cache
def _kernels(m, bn, bk, waves, sa, stagger, msplit, wl, sb, hoist):
    n, k = _N, _K
    wm, wn, wk = wl
    assert msplit in (1, 2)
    h0 = (m + msplit - 1) // msplit
    bm = (h0 + 15) // 16 * 16
    rm, rn = bm // 16, bn // 16
    threads = waves * 64
    tiles = k // bk
    compute_wgs = n // bn * msplit
    ksteps = bk // 32
    chunks = bk // 8
    # XOR swizzle of the 16-byte chunks of a row; the reads below see only row % 16, so the mask stays within it.
    swz = min(chunks, 16) - 1
    assert k % bk == 0 and n % bn == 0 and tiles & (tiles - 1) == 0
    assert wm * wn * wk == waves and rm % wm == 0 and rn % wn == 0 and ksteps % wk == 0
    rmw, rnw = rm // wm, rn // wn
    nloc = rmw * rnw
    assert bm * bk % (threads * 8) == 0 and bn * bk % (threads * 8) == 0
    na = bm * bk // (threads * 8)
    nb = bn * bk // (threads * 8)
    a_elems = bm * bk
    b_elems = bn * bk
    b_ring = sa * a_elems
    # Replay the DMA issue order (B then A per tile) to find how many DMAs may stay in flight before each tile.
    prologue = []
    for i in range(max(sa, sb) - 1):
        if i < min(sb - 1, tiles):
            prologue.append(("B", i))
        if i < min(sa - 1, tiles):
            prologue.append(("A", i))
    loop_issue = [[e for e in (("B", t + sb - 1), ("A", t + sa - 1)) if e[1] < tiles] for t in range(tiles)]
    events = list(prologue)
    waits = []
    for t in range(tiles):
        need = max(events.index(("B", t)), events.index(("A", t)))
        later = events[need + 1 :]
        waits.append(sum(nb if e[0] == "B" else na for e in later))
        assert waits[-1] <= 63
        events.extend(loop_issue[t])
    part_elems = waves * nloc * 64 * 8 if wk > 1 else 0
    ring_elems = sa * a_elems + sb * b_elems
    # Place the K partials clear of the ring slots the last tile reads, so a wave can write them
    # while the others still run their last MFMAs; failing that they sit behind a barrier.
    live = (
        (((tiles - 1) % sa) * a_elems, ((tiles - 1) % sa + 1) * a_elems),
        (
            b_ring + ((tiles - 1) % sb) * b_elems,
            b_ring + ((tiles - 1) % sb + 1) * b_elems,
        ),
    )
    part_base, part_barrier = 0, wk > 1
    if wk > 1:
        starts = sorted(
            {0, ring_elems} | {i * a_elems for i in range(sa)} | {b_ring + i * b_elems for i in range(sb)}
        )
        for c in starts:
            if (c + part_elems) * 2 <= _LDS_BYTES and all(c + part_elems <= lo or c >= hi for lo, hi in live):
                part_base, part_barrier = c, False
                break
    lds_elems = max(ring_elems, part_base + part_elems)
    assert lds_elems * 2 <= _LDS_BYTES

    @fx.struct
    class Storage:
        buf: fx.Array[fx.BFloat16, lds_elems, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        if const_expr(msplit > 1):
            # Partners one XCD round apart share an XCD and a column band; each owns half the rows.
            band = ((bid >> (_XCD_BITS + 1)) << _XCD_BITS) + (bid & (_XCDS - 1))
            part = (bid >> _XCD_BITS) & 1
            hrows = arith.select(part == fx.Int32(1), fx.Int32(m - h0), fx.Int32(h0))
            r0 = part * h0
        else:
            band = bid
        no = band * bn
        shared = fx.SharedAllocator().allocate(Storage).peek()
        sp = shared.buf.ptr
        lds_base = fx.Int32(fx.ptrtoint(sp))
        if const_expr(msplit > 1):
            ar = _resource(A, hrows * (k * 2), r0 * (k * 2))
        else:
            ar = _resource(A, m * k * 2)
        br = _resource(B, n * k * 2)

        def offsets(origin, count):
            """Global byte offsets in tile 0 of the ``count`` DMAs this thread issues for rows from ``origin``."""
            result = []
            for j in range_constexpr(count):
                linear = j * threads + tid
                row = linear // chunks
                col = (linear % chunks) ^ (row & swz)
                result.append((origin + row) * (k * 2) + col * 16)
            return result

        a_off = offsets(0, na)
        b_off = offsets(no, nb)

        def dma(rsrc, voff, lds_addr, pol=""):
            """One 16-byte-per-lane LDS DMA; ``pol`` is an optional cache-policy modifier."""
            uniform_addr = rocdl.readfirstlane(T.i32, _raw(lds_addr))
            llvm.InlineAsmOp(
                None,
                [uniform_addr, _raw(fx.Int32(voff)), rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen" + pol + " lds",
                "s,v,s,~{memory}",
                has_side_effects=True,
            )

        # Staggered first K tiles keep the bands of one XCD from requesting the same B columns at once.
        s0, s1 = stagger
        band_start = (band * s0 + (band >> _XCD_BITS) * s1) & (tiles - 1)

        def tile_byte(t):
            return ((band_start + t) & (tiles - 1)) * (bk * 2)

        def issue_b(t):
            b_lds = lds_base + (b_ring + (t % sb) * b_elems) * 2 + wave * (64 * 16)
            tb = tile_byte(t)
            # B is read once per CU, so load it non-temporally; A is re-read by every CU.
            for j in range_constexpr(nb):
                dma(br, b_off[j] + tb, b_lds + j * threads * 16, " nt")

        def issue_a(t):
            a_lds = lds_base + (t % sa) * (a_elems * 2) + wave * (64 * 16)
            tb = tile_byte(t)
            for j in range_constexpr(na):
                dma(ar, a_off[j] + tb, a_lds + j * threads * 16)

        def wait(outstanding):
            # Not fx.rocdl.s_waitcnt: the memory clobber keeps the compiler from moving LDS work across the wait.
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({outstanding})",
                "~{memory}",
                has_side_effects=True,
            )

        row16 = lane % 16
        quad = lane // 16
        wi = wave // (wn * wk)
        wj = (wave // wk) % wn
        wq = wave % wk

        def read_step(t, s):
            """LDS fragments of B and A for this wave's ``s``-th K step of tile ``t``."""
            a_base = (t % sa) * a_elems
            b_base = b_ring + (t % sb) * b_elems
            sw = (((wq + s * wk) * 4 + quad) ^ (row16 & swz)) * 8

            def frag(off):
                return fx.ptr_load(sp + off, result_type=fx.Vector.make_type(8, fx.BFloat16))

            bv = [frag(b_base + ((wj * rnw + j) * 16 + row16) * bk + sw) for j in range_constexpr(rnw)]
            av = [frag(a_base + ((wi * rmw + i) * 16 + row16) * bk + sw) for i in range_constexpr(rmw)]
            return bv, av

        def mma(bv, av, acc):
            out = list(acc)
            for i in range_constexpr(rmw):
                for j in range_constexpr(rnw):
                    p = i * rnw + j
                    out[p] = rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [bv[j], av[i], out[p], 0, 0, 0])
            return out

        zero = arith.constant_vector(0.0, T.vec(4, T.f32))
        acc = [zero] * nloc
        issue = {"A": issue_a, "B": issue_b}
        for e in prologue:
            issue[e[0]](e[1])
        for t in range_constexpr(tiles):
            wait(waits[t])
            gpu.barrier()
            if const_expr(hoist):
                frags = [read_step(t, s) for s in range_constexpr(ksteps // wk)]
                for e in loop_issue[t]:
                    issue[e[0]](e[1])
                for bv, av in frags:
                    acc = mma(bv, av, acc)
            else:
                for e in loop_issue[t]:
                    issue[e[0]](e[1])
                for s in range_constexpr(ksteps // wk):
                    acc = mma(*read_step(t, s), acc)

        # Fixed-order reduction of the wk K-partials of each tile through LDS (none if wk == 1).
        if const_expr(wk > 1):
            if const_expr(part_barrier):
                gpu.barrier()
            for p in range_constexpr(nloc):
                if wq != p % wk:
                    off = part_base + ((wave * nloc + p) * 64 + lane) * 8
                    fx.ptr_store(vector.bitcast(T.vec(8, T.bf16), _raw(acc[p])), sp + off)
            gpu.barrier()

        if const_expr(msplit > 1):
            cr = _resource(C, hrows * (n * 2), r0 * (n * 2))
        else:
            cr = _resource(C, m * n * 2)

        def store(p, total):
            i = wi * rmw + p // rnw
            j = wj * rnw + p % rnw
            row = i * 16 + row16
            col = no + j * 16 + quad * 4
            packed = vector.bitcast(T.vec(2, T.i32), _raw(arith.truncf(T.vec(4, T.bf16), total)))
            rocdl.raw_ptr_buffer_store(
                packed,
                cr,
                _raw(fx.Int32((row * n + col) * 2)),
                _raw(fx.Int32(0)),
                aux=ir.IntegerAttr.get(T.i32, 0),
            )

        for p in range_constexpr(nloc):
            if const_expr(wk == 1):
                store(p, acc[p])
            else:
                owner = p % wk
                if wq == owner:
                    total = None
                    for s in range_constexpr(wk):
                        if const_expr(s == owner):
                            v = acc[p]
                        else:
                            src = wave - wq + s
                            off = part_base + ((src * nloc + p) * 64 + lane) * 8
                            v = fx.ptr_load(
                                sp + off,
                                result_type=fx.Vector.make_type(8, fx.BFloat16),
                            )
                            v = vector.bitcast(T.vec(4, T.f32), _raw(v))
                        total = v if total is None else arith.addf(total, v)
                    store(p, total)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm(C, A, B).launch(grid=(compute_wgs,), block=(threads,), stream=stream)

    return launch


@functools.cache
def _launch_for(shape, device):
    m = shape[0]
    cfg = _config(m)
    out_example = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    a_example = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_example = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    # Preload the three pointer arguments (two SGPRs each) so the first DMA need not wait on kernarg loads.
    compiled = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 3 * 2}}](
        _kernels(m, *cfg),
        _ptr(out_example, fx.BFloat16),
        _ptr(a_example, fx.BFloat16),
        _ptr(b_example, fx.BFloat16),
        fx.Stream(torch.cuda.current_stream(device)),
    )

    def launch(a, b, out):
        compiled(
            _ptr(out, fx.BFloat16),
            _ptr(a, fx.BFloat16),
            _ptr(b, fx.BFloat16),
            fx.Stream(torch.cuda.current_stream(a.device)),
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    """Compute ``out = a @ b.T`` for bf16 ``a`` [m, k] and ``b`` [n, k]; ``bias`` is absent."""
    if not trans_b or bias is not None:
        raise ValueError("only trans_b=True without bias is supported")
    launch = _launch_for(tuple(a.shape), a.device)
    launch(a, b, out)


# ---- check variant: the same builder at a configuration of the caller's -----------------------------------------
@functools.cache
def _variant(m, cfg):
    out_example = torch.empty((m, _N), device="cuda", dtype=torch.bfloat16)
    a_example = torch.empty((m, _K), device="cuda", dtype=torch.bfloat16)
    b_example = torch.empty((_N, _K), device="cuda", dtype=torch.bfloat16)
    return flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 3 * 2}}](
        _kernels(m, *cfg),
        _ptr(out_example, fx.BFloat16),
        _ptr(a_example, fx.BFloat16),
        _ptr(b_example, fx.BFloat16),
        fx.Stream(torch.cuda.current_stream()),
    )


def make_run(cfg):
    """A run() with (BN, BK, waves, A stages, stagger, M parts, (wm, wn, wk), B stages, hoist) given; m <= 16 rows
    of the delivered table are (16, 256, 4, 8, (3, 1), 1, (1, 1, 4), 8, False)."""
    cfg = tuple(cfg)

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        _variant(a.shape[0], cfg)(
            _ptr(out, fx.BFloat16), _ptr(a, fx.BFloat16), _ptr(b, fx.BFloat16),
            fx.Stream(torch.cuda.current_stream(a.device)),
        )

    return run_variant
