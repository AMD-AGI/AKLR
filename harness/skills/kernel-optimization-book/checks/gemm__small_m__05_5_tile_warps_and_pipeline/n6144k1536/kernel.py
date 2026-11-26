"""Skinny-m BF16 NT GEMM ``out = a @ b.T`` in FlyDSL: each workgroup streams one column band of
``b`` once through LDS DMA rings and sums its waves' K partials in a fixed order, so the result is
bitwise reproducible; workgroups on the CUs left idle pull later ``b`` tiles into L2."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, vector
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

_N = 6144
_K = 1536
_CUS = 256
_XCDS = 8
_LDS_BYTES = 160 * 1024
_OOB = 0x40000000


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
    """Tuned (BN, BK, waves, A stages, first L2-prefetched K tile or 0, K-tile stagger, M split,
    wave layout, B stages[, issue A before B]) for one m; the layout (wm, wn, wk) splits the waves
    over row tiles, column tiles and K steps of a tile; only wk > 1 reduces partials through LDS."""
    if m >= 96:
        return 64, 128, 16, 3, 4, 11, 1, (2, 4, 2), 4, 1
    if m > 32:
        return 64, 128, 8, 4, 5, 7, 1, (2, 2, 2), 4
    if m <= 8:
        return 32, 128, 2, 8, 0, 0, 0, (1, 2, 1), 8, 1
    if m <= 16:
        return 32, 128, 4, 6, 9, 0, 0, (1, 2, 2), 5
    return 32, 128, 4, 6, 6, 7, 0, (1, 2, 2), 5, 1


@functools.cache
def _kernels(m, bn, bk, waves, sa, pf_t0, stagger, msplit, wl, sb, af=0, probe=False):
    n, k = _N, _K
    wm, wn, wk = wl
    h0 = (m + 1) // 2 if msplit else m
    bm = (h0 + 15) // 16 * 16
    rm, rn = bm // 16, bn // 16
    threads = waves * 64
    tiles = k // bk
    compute_wgs = n // bn * (2 if msplit else 1)
    # Workgroups for the CUs the compute grid leaves idle, an equal number per XCD.
    pf_wgs = _CUS - compute_wgs if pf_t0 else 0
    per_pf = compute_wgs // pf_wgs if pf_wgs else 0
    assert pf_wgs == 0 or (pf_wgs % _XCDS == 0 and compute_wgs % pf_wgs == 0)
    pf_depth = 48
    pbn = bn // 2 if msplit else bn
    pnb = -(-pbn * bk // (threads * 8))
    ksteps = bk // 32
    chunks = bk // 8
    assert k % bk == 0 and n % bn == 0 and bn * bk % (threads * 8) == 0
    assert wm * wn * wk == waves and rm % wm == 0 and rn % wn == 0 and ksteps % wk == 0
    rmw, rnw = rm // wm, rn // wn
    nloc = rmw * rnw
    # A loads only its real rows (padded rows feed no stored output); DMAs past them fall out of range.
    na = -(-(bm if msplit else min(bm, m)) * bk // (threads * 8))
    nb = bn * bk // (threads * 8)
    # A is an L2 hit and B comes cold from HBM, so each has its own ring depth.
    a_elems = max(bm * bk, na * threads * 8)
    b_elems = bn * bk
    b_ring = sa * a_elems
    # Replay the DMA issue order to find how many DMAs may stay in flight before each tile.
    order = ("A", "B") if af else ("B", "A")

    def step(i, lim_a, lim_b):
        return [(x, i) for x in order if i < (lim_a if x == "A" else lim_b)]

    events = []
    for i in range(max(sa, sb) - 1):
        events += step(i, min(sa - 1, tiles), min(sb - 1, tiles))
    waits = []
    for t in range(tiles):
        need = max(events.index(("B", t)), events.index(("A", t)))
        later = events[need + 1 :]
        waits.append(sum(nb if e[0] == "B" else na for e in later))
        assert waits[-1] <= 63
        events += [
            (x, t + (sa if x == "A" else sb) - 1) for x in order if t + (sa if x == "A" else sb) - 1 < tiles
        ]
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
        if const_expr(msplit):
            # Partners one XCD round apart share an XCD and a column band; each owns half the rows.
            band = (bid // (2 * _XCDS)) * _XCDS + bid % _XCDS
            half = (bid // _XCDS) % 2
            hrows = arith.select(half == fx.Int32(0), fx.Int32(h0), fx.Int32(m - h0))
            r0 = half * h0
        else:
            band = bid
        no = band * bn
        shared = fx.SharedAllocator().allocate(Storage).peek()
        sp = shared.buf.ptr
        lds_base = fx.Int32(fx.ptrtoint(sp))
        if const_expr(msplit):
            ar = _resource(A, hrows * (k * 2), r0 * (k * 2))
        else:
            ar = _resource(A, m * k * 2)
        br = _resource(B, n * k * 2)

        # Per-thread global byte offsets (tile 0) of every DMA this thread issues.
        def offsets(origin, count, rows=None):
            result = []
            for j in range_constexpr(count):
                linear = j * threads + tid
                row = linear // chunks
                off = (origin + row) * (k * 2) + ((linear % chunks) ^ (row % chunks)) * 16
                if const_expr(rows is not None and (j + 1) * threads > rows * chunks):
                    # Rows past the tile belong to the next band: send them out of range.
                    off = arith.select(row < fx.Int32(rows), off, fx.Int32(_OOB))
                result.append(off)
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

        def tile_byte(t, start):
            """Byte offset of the t-th K tile visited from tile ``start``; staggered starts keep the
            workgroups of an XCD from requesting the same A lines from L2 at once."""
            if const_expr(stagger == 0):
                return t * bk * 2
            tt = start + t
            tt = arith.select(tt >= fx.Int32(tiles), tt - tiles, tt)
            return tt * (bk * 2)

        def start_tile(band):
            # band // _XCDS indexes the workgroup within its XCD, so phases differ inside an XCD.
            return ((band // _XCDS) * stagger) % tiles if stagger else 0

        def issue_b(t):
            b_lds = lds_base + (b_ring + (t % sb) * b_elems) * 2 + wave * (64 * 16)
            tb = tile_byte(t, start_tile(band))
            # B is read once per CU, so load it non-temporally; A is re-read by every CU.
            for j in range_constexpr(nb):
                dma(br, b_off[j] + tb, b_lds + j * threads * 16, " nt")

        def issue_a(t):
            a_lds = lds_base + (t % sa) * (a_elems * 2) + wave * (64 * 16)
            tb = tile_byte(t, start_tile(band))
            for j in range_constexpr(na):
                dma(ar, a_off[j] + tb, a_lds + j * threads * 16)

        def wait(outstanding):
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

        def compute(t, acc):
            if const_expr(probe):
                # check probe: the loop's LDS reads and MFMAs deleted, its DMAs kept (wrong output by design)
                return [v for v in acc]
            a_base = (t % sa) * a_elems
            b_base = b_ring + (t % sb) * b_elems
            out = [v for v in acc]
            for s in range_constexpr(ksteps // wk):
                kk = wq + s * wk
                chunk = kk * 4 + quad
                sw = (chunk ^ row16) * 8
                bv = []
                av = []
                for j in range_constexpr(rnw):
                    off = b_base + ((wj * rnw + j) * 16 + row16) * bk + sw
                    bv.append(fx.ptr_load(sp + off, result_type=fx.Vector.make_type(8, fx.BFloat16)))
                for i in range_constexpr(rmw):
                    off = a_base + ((wi * rmw + i) * 16 + row16) * bk + sw
                    av.append(fx.ptr_load(sp + off, result_type=fx.Vector.make_type(8, fx.BFloat16)))
                for i in range_constexpr(rmw):
                    for j in range_constexpr(rnw):
                        p = i * rnw + j
                        out[p] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [bv[j], av[i], out[p], 0, 0, 0]
                        )
            return out

        if bid >= fx.Int32(compute_wgs):
            # Pull later K tiles of the B bands of this XCD into L2; the LDS copies are discarded.
            pidx = bid - compute_wgs
            xcd = pidx % _XCDS
            grp = pidx // _XCDS
            p_off = []
            p_start = []
            for jj in range_constexpr(per_pf):
                if const_expr(msplit):
                    i = grp * per_pf + jj
                    cbb = xcd + _XCDS * (i // 2)
                    p_off.append(offsets((cbb * 2 + i % 2) * pbn, pnb, pbn))
                    p_start.append(start_tile(cbb))
                else:
                    cb = xcd + _XCDS * (grp * per_pf + jj)
                    p_off.append(offsets(cb * bn, nb))
                    p_start.append(start_tile(cb))
            issued = 0
            for t in range_constexpr(pf_t0, tiles):
                for jj in range_constexpr(per_pf):
                    tb = tile_byte(t, p_start[jj])
                    for j in range_constexpr(pnb):
                        dma(
                            br,
                            p_off[jj][j] + tb,
                            lds_base + wave * (64 * 16) + j * threads * 16,
                        )
                        issued += 1
                if const_expr(issued > pf_depth):
                    wait(pf_depth)
            wait(0)
        else:
            zero = arith.constant_vector(0.0, T.vec(4, T.f32))
            acc = [zero] * nloc
            issuers = {"A": issue_a, "B": issue_b}
            for i in range_constexpr(max(sa, sb) - 1):
                for x, ti in step(i, min(sa - 1, tiles), min(sb - 1, tiles)):
                    issuers[x](ti)
            for t in range_constexpr(tiles):
                wait(waits[t])
                gpu.barrier()
                for x in order:
                    ti = t + (sa if x == "A" else sb) - 1
                    if const_expr(ti < tiles):
                        issuers[x](ti)
                acc = compute(t, acc)

            # Fixed-order reduction of the wk K-partials of each tile through LDS (none if wk == 1).
            if const_expr(wk > 1):
                if const_expr(part_barrier):
                    gpu.barrier()
                for p in range_constexpr(nloc):
                    if wq != p % wk:
                        off = part_base + ((wave * nloc + p) * 64 + lane) * 8
                        fx.ptr_store(vector.bitcast(T.vec(8, T.bf16), _raw(acc[p])), sp + off)
                gpu.barrier()

            if const_expr(msplit):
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
        gemm(C, A, B).launch(grid=(compute_wgs + pf_wgs,), block=(threads,), stream=stream)

    return launch


@functools.cache
def _launch_for(shape, device):
    m = shape[0]
    cfg = _config(m)
    out_example = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    a_example = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_example = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    # Preload the pointer arguments into SGPRs so the first DMA need not wait on kernarg loads.
    compiled = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 6}}](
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


# ---- check variant: the delivered builder at a configuration of the caller's, or its no-compute probe --------------
@functools.cache
def _variant(m, cfg, probe):
    out_example = torch.empty((m, _N), device="cuda", dtype=torch.bfloat16)
    a_example = torch.empty((m, _K), device="cuda", dtype=torch.bfloat16)
    b_example = torch.empty((_N, _K), device="cuda", dtype=torch.bfloat16)
    return flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 6}}](
        _kernels(m, *cfg, probe=probe),
        _ptr(out_example, fx.BFloat16),
        _ptr(a_example, fx.BFloat16),
        _ptr(b_example, fx.BFloat16),
        fx.Stream(torch.cuda.current_stream()),
    )


def make_run(cfg=None, probe=False):
    """A run() at cfg (the delivered _config(m) when None); probe=True deletes the loop's compute."""

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        m = a.shape[0]
        _variant(m, tuple(cfg) if cfg else _config(m), probe)(
            _ptr(out, fx.BFloat16), _ptr(a, fx.BFloat16), _ptr(b, fx.BFloat16),
            fx.Stream(torch.cuda.current_stream(a.device)),
        )

    return run_variant
