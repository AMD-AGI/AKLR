"""bf16 GEMM family out = a @ b^T in FlyDSL, dispatched per shape; every path is one launch with each output
element summed in one fixed order. n=7168: at k=512 and 768 a workgroup DMAs the whole K of its rows of A and B
into LDS up front and its waves split the tile over M and N (whole-K tiles); elsewhere one workgroup streams a
column band of B through LDS rings while workgroups on idle CUs pull later B tiles into L2 (band stream).
n=3648, k=7168: m 8 splits K across a workgroup's waves over 16-column tiles; from m 16 K is also split across 2
or 4 workgroups whose waves share one LDS ring; their fp32 (or 24-bit) partials meet in a wait-free exchange-arrival
tree, or each split sums its share of the tile after a bounded wait that hands the share on if it runs out. Shapes
without a FlyDSL path fall back to torch.matmul."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector, as_ir_value


_LDS_BYTES = 163840  # per CU
_XCDS = 8  # the hardware deals workgroup i to XCD i % _XCDS
_CUS = 256


def _unwrap(value):
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    depth = 0
    while depth < 10 and not isinstance(value, ir.Value):
        if hasattr(value, "_value"):
            value = value._value
        elif hasattr(value, "value"):
            value = value.value
        else:
            break
        depth += 1
    return value


def _as_i32(v):
    if isinstance(v, int):
        return fx.arith.constant(v)
    v = _unwrap(fx.arith.unwrap(v))
    t = v.type
    if isinstance(t, ir.IntegerType):
        if t.width == 32:
            return v
        if t.width > 32:
            return std_arith.TruncIOp(T.i32, v).result
        return std_arith.ExtSIOp(T.i32, v).result
    return std_arith.IndexCastOp(T.i32, v).result


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _bstore(data, rsrc, elem_off, aux=0):
    data = _unwrap(fx.arith.unwrap(data))
    dt = data.type
    et = dt.element_type if hasattr(dt, "element_type") else dt
    off = std_arith.MulIOp(_as_i32(elem_off), fx.arith.constant(et.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=_aux(aux))


def _ptr_rsrc_t(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


# ---------------------------------------------------------------- n=7168, the whole K in LDS (k=512, 768)

_whole_N = 7168
_whole_TILE_K = 64  # K per LDS chunk: one async DMA group and one wait each
_whole_C_AUX = 16  # sc1 on the C stores
_COL_OOB = 0x3FFFFFFF  # element offset past every C descriptor (x2 bytes stays below 2**32 with row deltas)
_VMCNT_MAX = 63


def _whole_swz(row):
    """XOR key of a tile row's 16 B slots: row pairs share a key, so one ds_read_b128 pass spans all banks."""
    return (row // 2) % 8


def _whole_gep(base_ptr, byte_offset):
    if isinstance(byte_offset, int):
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [byte_offset], T.i8, None).result
    return llvm.GEPOp(base_ptr.type, base_ptr, [fx.arith.unwrap(byte_offset)], [-(2**31)], T.i8, None).result


def _build_whole(m, K, TILE_M, TILE_N, WAVES_M, WAVES_N, PAIR, RING=0):
    """Each workgroup DMAs its rows of A and B over all of K into XOR-swizzled LDS in 64-K chunks, then its waves
    (M x N, no K split) run the MFMAs chunk by chunk as each chunk lands; every output is one MFMA chain in K order.
    RING 0 puts all chunks in LDS up front; RING > 0 streams them through RING slots, which lets two or three
    workgroups share a CU."""
    n, k = _whole_N, K
    BK = _whole_TILE_K
    CHUNKS = k // BK
    THREADS = WAVES_M * WAVES_N * 64
    WARP_M = TILE_M // WAVES_M
    WARP_N = TILE_N // WAVES_N
    M_STEPS = WARP_M // 16
    N_STEPS = WARP_N // 16
    assert M_STEPS >= 1 and N_STEPS >= 1 and n % TILE_N == 0
    assert not PAIR or (N_STEPS == 2 and TILE_N % 32 == 0)
    N_BLOCKS = n // TILE_N
    M_BLOCKS = (m + TILE_M - 1) // TILE_M
    ROW_BYTES = BK * 2
    A_BYTES = TILE_M * ROW_BYTES
    B_BYTES = TILE_N * ROW_BYTES
    CHUNK_BYTES = A_BYTES + B_BYTES
    SLOTS = RING if RING else CHUNKS
    assert 2 <= SLOTS <= CHUNKS
    LDS_TOTAL = SLOTS * CHUNK_BYTES
    assert LDS_TOTAL <= _LDS_BYTES
    DMA_PER_WAVE = 64 * 16
    DMA_PER_PASS = WAVES_M * WAVES_N * DMA_PER_WAVE
    A_DMAS = A_BYTES // DMA_PER_PASS
    B_DMAS = B_BYTES // DMA_PER_PASS
    assert A_DMAS * DMA_PER_PASS == A_BYTES and B_DMAS * DMA_PER_PASS == B_BYTES
    PER_CHUNK = A_DMAS + B_DMAS
    Lds = fx.Array[fx.Float32, LDS_TOTAL // 4, 16]
    ROWS_PER_PASS = THREADS // 8

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n7168_whole(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wid = tid // 64
        pid = fx.block_idx.x
        if const_expr(M_BLOCKS == 1):
            bm = 0
            bn = pid
        else:
            bm = pid // N_BLOCKS
            bn = pid % N_BLOCKS
        a_rsrc = _ptr_rsrc_t(A, m * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m * n * 2)

        lds = fx.SharedAllocator().allocate(Lds).peek().ptr
        lds_base = fx.to_llvm_ptr(lds)
        # kbcheck variant: N as a runtime SGPR the compiler cannot fold, as a kernel serving any N would see it.
        _ncols = fx.Int32(llvm.InlineAsmOp(T.i32, [], f"s_mov_b32 $0, {n}", "=s").result)
        wave_base = _whole_gep(lds_base, rocdl.readfirstlane(T.i64, fx.Int64(wid * DMA_PER_WAVE)))
        asm = "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds"

        # DMA pass p: thread t fills row p*ROWS_PER_PASS + t//8, physical slot t%8 = logical ^ _whole_swz(row).
        drow = tid // 8
        dslot = tid % 8
        a_goff = []
        for p in range_constexpr(A_DMAS):
            lrow = p * ROWS_PER_PASS + drow
            row = bm * TILE_M + lrow
            if const_expr(M_BLOCKS * TILE_M > m):
                row = (row < fx.Int32(m)).select(row, fx.Int32(0))
            a_goff.append((row * k + (dslot ^ _whole_swz(lrow)) * 8) * 2)
        b_goff = []
        for p in range_constexpr(B_DMAS):
            lrow = p * ROWS_PER_PASS + drow
            if const_expr(PAIR):
                # Within each 32-row block, LDS row 16j+4q+v holds column 8q+4j+v, so a lane's two
                # N fragments hold 8 adjacent C columns.
                x = lrow % 32
                tcol = (lrow - x) + ((x // 4) % 4) * 8 + (x // 16) * 4 + x % 4
            else:
                tcol = lrow
            b_goff.append(((bn * TILE_N + tcol) * k + (dslot ^ _whole_swz(lrow)) * 8) * 2)

        def issue(rsrc, sb, goff):
            args = [_whole_gep(wave_base, sb), fx.arith.unwrap(goff), rsrc]
            llvm.InlineAsmOp(None, args, asm, "s,v,s", has_side_effects=True)

        def issue_chunk(c):
            base = (c % SLOTS) * CHUNK_BYTES
            for p in range_constexpr(A_DMAS):
                issue(a_rsrc, base + p * DMA_PER_PASS, a_goff[p] + c * ROW_BYTES)
            for p in range_constexpr(B_DMAS):
                issue(b_rsrc, base + A_BYTES + p * DMA_PER_PASS, b_goff[p] + c * ROW_BYTES)

        for c in range_constexpr(CHUNKS if not RING else RING - 1):
            issue_chunk(c)

        r = lane % 16
        kq = lane // 16
        wm = wid // WAVES_N * WARP_M
        wn = wid % WAVES_N * WARP_N
        a_fo = []
        b_fo = []
        for h in range_constexpr(2):
            a_fo.append(
                [
                    fx.Int64((wm + i * 16 + r) * ROW_BYTES + ((h * 4 + kq) ^ _whole_swz(wm + i * 16 + r)) * 16)
                    for i in range(M_STEPS)
                ]
            )
            b_fo.append(
                [
                    fx.Int64(
                        A_BYTES + (wn + j * 16 + r) * ROW_BYTES + ((h * 4 + kq) ^ _whole_swz(wn + j * 16 + r)) * 16
                    )
                    for j in range(N_STEPS)
                ]
            )

        def frag(off, c):
            p = _whole_gep(lds_base, off + (c % SLOTS) * CHUNK_BYTES)
            return llvm.LoadOp(T.bf16x8, p, alignment=16).result

        def wait_barrier(cnt):
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({cnt})\n\ts_barrier", "~{memory}", has_side_effects=True)

        blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(M_STEPS * N_STEPS)]
        for c in range_constexpr(CHUNKS):
            rocdl.sched_barrier(0)
            # vmcnt counts to 63 and issue stalls there, so a capped count only waits longer.
            issued = CHUNKS if not RING else min(CHUNKS, c + RING - 1)
            wait_barrier(min(_VMCNT_MAX, (issued - 1 - c) * PER_CHUNK))
            # Past the barrier every wave has read chunk c - 1, whose slot the next chunk of the ring reuses.
            if const_expr(RING and c + RING - 1 < CHUNKS):
                issue_chunk(c + RING - 1)
            rocdl.sched_barrier(0)
            fr = [
                ([frag(b_fo[h][j], c) for j in range(N_STEPS)], [frag(a_fo[h][i], c) for i in range(M_STEPS)])
                for h in range(2)
            ]
            for h in range_constexpr(2):
                bf, af = fr[h]
                for i in range_constexpr(M_STEPS):
                    for j in range_constexpr(N_STEPS):
                        acc[i * N_STEPS + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                            T.f32x4, bf[j], af[i], acc[i * N_STEPS + j], 0, 0, blgp
                        ).res

        # Rows >= m fall past the C descriptor's num_records, so the store drops them.
        if const_expr(PAIR):
            for i in range_constexpr(M_STEPS):
                lo = Vector(acc[i * 2 + 0]).to(fx.BFloat16)
                v8 = lo.shuffle(Vector(acc[i * 2 + 1]).to(fx.BFloat16), list(range(8)))
                if const_expr(i == 0):
                    # kbcheck variant: column bound selected once on the sub-tile-independent offset.
                    col = bn * TILE_N + wn + kq * 8
                    cbase = (col < _ncols).select((bm * TILE_M + wm + r) * n + col, fx.Int32(_COL_OOB))
                _bstore(v8, c_rsrc, cbase + i * 16 * n, _whole_C_AUX)
        else:
            cbases = []
            for i in range_constexpr(M_STEPS):
                for j in range_constexpr(N_STEPS):
                    cast = Vector(acc[i * N_STEPS + j]).to(fx.BFloat16)
                    if const_expr(i == 0):
                        # kbcheck variant: column bound selected once per column on the row-independent offset.
                        col = bn * TILE_N + wn + j * 16 + kq * 4
                        cbases.append((col < _ncols).select((bm * TILE_M + wm + r) * n + col, fx.Int32(_COL_OOB)))
                    _bstore(cast, c_rsrc, cbases[j] + i * 16 * n, _whole_C_AUX)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_whole(A, B, C).launch(
            grid=(M_BLOCKS * N_BLOCKS, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


# ---------------------------------------------------------------- column-band stream (n=7168, k=768 / 1536)

_band_OOB = 0x40000000
# Preload the three pointer arguments into SGPRs so the first DMA need not wait on kernarg loads.
_BAND_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 6}}


def _band_raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _band_resource(ptr, nbytes, byte_offset=None):
    addr = fx.Int64(fx.ptrtoint(ptr))
    if byte_offset is not None:
        addr = addr + fx.Int64(byte_offset)
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _band_raw(addr)).result
    size = arith.constant(nbytes, type=T.i64) if isinstance(nbytes, int) else fx.Int64(nbytes)
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base,
        _band_raw(arith.constant(0, type=T.i16)),
        _band_raw(size),
        _band_raw(arith.constant((7 << 12) | (4 << 15), type=T.i32)),
    ).result


@functools.cache
def _band_build(m, n, k, bn, bk, waves, sa, pf_t0, stagger, msplit, wl, sb, af=0):
    """Each workgroup streams one bn-column band of B once through LDS DMA rings (A and B rings of their own
    depths sa / sb, K tiles of bk) and its waves (wm, wn, wk) split row tiles, column tiles and K steps; the wk
    K partials are summed through LDS in wave order. msplit gives each band two workgroups one XCD round apart,
    each owning half the rows. From K tile pf_t0, workgroups on the CUs the bands leave idle pull later B tiles
    of their XCD's bands into L2. stagger rotates each workgroup's first K tile by (band // 8) * stagger."""
    wm, wn, wk = wl
    h0 = (m + 1) // 2 if msplit else m
    bm = (h0 + 15) // 16 * 16
    rm, rn = bm // 16, bn // 16
    threads = waves * 64
    tiles = k // bk
    compute_wgs = n // bn * (2 if msplit else 1)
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
        (b_ring + ((tiles - 1) % sb) * b_elems, b_ring + ((tiles - 1) % sb + 1) * b_elems),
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
    class BandStorage:
        buf: fx.Array[fx.BFloat16, lds_elems, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_band(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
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
        shared = fx.SharedAllocator().allocate(BandStorage).peek()
        sp = shared.buf.ptr
        lds_base = fx.Int32(fx.ptrtoint(sp))
        if const_expr(msplit):
            ar = _band_resource(A, hrows * (k * 2), r0 * (k * 2))
        else:
            ar = _band_resource(A, m * k * 2)
        br = _band_resource(B, n * k * 2)

        # Per-thread global byte offsets (tile 0) of every DMA this thread issues.
        def offsets(origin, count, rows=None):
            result = []
            for j in range_constexpr(count):
                linear = j * threads + tid
                row = linear // chunks
                off = (origin + row) * (k * 2) + ((linear % chunks) ^ (row % chunks)) * 16
                if const_expr(rows is not None and (j + 1) * threads > rows * chunks):
                    # Rows past the tile belong to the next band: send them out of range.
                    off = arith.select(row < fx.Int32(rows), off, fx.Int32(_band_OOB))
                result.append(off)
            return result

        a_off = offsets(0, na)
        b_off = offsets(no, nb)

        def dma(rsrc, voff, lds_addr, pol=""):
            """One 16-byte-per-lane LDS DMA; ``pol`` is an optional cache-policy modifier."""
            uniform_addr = rocdl.readfirstlane(T.i32, _band_raw(lds_addr))
            llvm.InlineAsmOp(
                None,
                [uniform_addr, _band_raw(fx.Int32(voff)), rsrc],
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
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({outstanding})", "~{memory}", has_side_effects=True)

        row16 = lane % 16
        quad = lane // 16
        wi = wave // (wn * wk)
        wj = (wave // wk) % wn
        wq = wave % wk

        def compute(t, acc):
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
                        out[p] = rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [bv[j], av[i], out[p], 0, 0, 0])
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
                        dma(br, p_off[jj][j] + tb, lds_base + wave * (64 * 16) + j * threads * 16)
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
                        fx.ptr_store(vector.bitcast(T.vec(8, T.bf16), _band_raw(acc[p])), sp + off)
                gpu.barrier()

            if const_expr(msplit):
                cr = _band_resource(C, hrows * (n * 2), r0 * (n * 2))
            else:
                cr = _band_resource(C, m * n * 2)

            def store(p, total):
                i = wi * rmw + p // rnw
                j = wj * rnw + p % rnw
                row = i * 16 + row16
                col = no + j * 16 + quad * 4
                packed = vector.bitcast(T.vec(2, T.i32), _band_raw(arith.truncf(T.vec(4, T.bf16), total)))
                rocdl.raw_ptr_buffer_store(
                    packed, cr, _band_raw(fx.Int32((row * n + col) * 2)), _band_raw(fx.Int32(0)),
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
                                v = fx.ptr_load(sp + off, result_type=fx.Vector.make_type(8, fx.BFloat16))
                                v = vector.bitcast(T.vec(4, T.f32), _band_raw(v))
                            total = v if total is None else arith.addf(total, v)
                        store(p, total)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm_band(C, A, B).launch(grid=(compute_wgs + pf_wgs,), block=(threads,), stream=stream)

    return launch


# ---------------------------------------------------------------- n=3648, k=7168
# Two builders: skw, whose waves split K inside one workgroup over a narrow N tile and fold in LDS in wave
# order; sk, which splits K across workgroups whose fp32 partials meet in an exchange-arrival tree (no
# workgroup waits on another).

_sk_WARP = 64
# Largest MUBUF immediate offset that keeps 16 B alignment.
_sk_IMM_MAX = 4096 - 16
_sk_LDS_BYTES = 160 * 1024


def _sk_gep(base_ptr, byte_offset=None, static_byte_offset=0):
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
        dyn, const = [off], [-(2**31)]  # GEP's marker for an index taken from the dynamic operands
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


@functools.cache
def _sk_build_skw(m, n, k, W, TN, R, TM=16, TME=None, ROT=0, XG=0, BNT=0):
    """W waves split K over one output tile of TME rows (TM, or 8 whose rows MFMA columns 8-15 repeat) and TN
    columns; each wave DMAs its K lines of B and A into an R-slot XOR-swizzled LDS ring. B is the MFMA A operand.
    A rows at or past m and B rows past TN read zero; ring bytes no DMA fills feed only MFMA columns that are
    not stored."""
    THREADS = _sk_WARP * W
    LINE = 64
    DMA_BYTES = _sk_WARP * 16
    FRAG_BYTES = 16 * LINE * 2
    A_BYTES = TM * LINE * 2
    FR = TM // 16
    # TME = 8: an M-block takes 8 rows of A; MFMA columns 8-15 repeat them and are not stored.
    if TME is None:
        TME = TM
    assert TME == TM or (TME == 8 and TM == 16)
    assert TN in (2, 4, 8, 16) and k % (W * LINE) == 0 and n % TN == 0
    NB = n // TN
    MT = (m + TME - 1) // TME
    KW = k // W
    J = KW // LINE
    EDGE = m % TM != 0
    DA = TM // 8
    if TME == 8:
        DA_EFF = 1
    elif EDGE:
        DA_EFF = min(DA, (m + 7) // 8)
    else:
        DA_EFF = DA
    DB = (TN + 7) // 8
    DL = DA_EFF + DB
    LB = A_BYTES + DB * DMA_BYTES
    WAVE_BYTES = R * LB
    assert FR * _sk_WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= _sk_LDS_BYTES
    assert DL * (R - 1) <= 63 and R <= J  # vmcnt counts to 63
    # Built only with XG 0, ROT 0, one M-block and TN 16: workgroup pid owns column tile pid.
    assert XG == 0 and ROT == 0 and MT == 1 and TN == 16
    GRID = MT * NB

    @fx.struct
    class SkwStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((m, k), (k, 1)))),
            num_records_bytes=m * k * 2,
        )
        Cb = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1)))),
            num_records_bytes=m * n * 2,
        )
        Bb = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1)))),
            num_records_bytes=n * k * 2,
        )
        a_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        b_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        c_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))

        lds = fx.SharedAllocator().allocate(SkwStorage)
        lds_base = fx.to_llvm_ptr(lds.ops.peek().ptr)

        tid = fx.thread_idx.x
        wid = tid // _sk_WARP
        lane = tid % _sk_WARP
        pid = fx.block_idx.x
        n_tile = pid
        m0 = 0
        n0 = n_tile * TN

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = _sk_gep(lds_base, wave_off)

        drow = lane // 8
        dchunk = (lane % 8) ^ drow
        k_lane = fx.Index(wid * KW + dchunk * 8)
        a_goff = [fx.Int32((fx.Index(m0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DA_EFF)]
        b_goff = [fx.Int32((fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DB)]

        def dma(rsrc, lds_ptr, goff, pre, imm=0, pol=""):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, as_ir_value(goff), as_ir_value(rsrc)],
                f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:{imm} sc0{pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def issue_line(jj, pre=""):
            sl = jj % R
            for d in range_constexpr(DL):
                is_a = d < DA_EFF
                dd = d if is_a else d - DA_EFF
                lds_off = sl * LB + (0 if is_a else A_BYTES) + dd * DMA_BYTES
                goff = (a_goff if is_a else b_goff)[dd]
                rsrc = a_rsrc if is_a else b_rsrc
                d_pre = pre if d == 0 else ""
                # B is read once, A by every N tile: BNT streams B non-temporally.
                pol = " nt" if (BNT and not is_a) else ""
                imm = min(jj * LINE * 2, lds_off, _sk_IMM_MAX)
                rest = jj * LINE * 2 - imm
                if const_expr(rest != 0):
                    goff = goff + rest
                dma(rsrc, _sk_gep(wave_ptr, static_byte_offset=lds_off - imm), goff, d_pre, imm=imm, pol=pol)

        for jj in range_constexpr(R):
            issue_line(jj)

        lr = lane % 16
        g = lane // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        a_hi = 0 if TME == 8 else (lr // 8) * DMA_BYTES
        a_ptr = [_sk_gep(wave_ptr, arith.index_cast(T.i64, fx.Index(a_hi + sw[h]))) for h in range_constexpr(2)]
        b_hi = (lr // 8) * DMA_BYTES if DB == 2 else 0
        b_ptr = [
            _sk_gep(wave_ptr, arith.index_cast(T.i64, fx.Index(b_hi + sw[h] + A_BYTES)))
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(8, T.bf16)
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(FR)]
        for jj in range_constexpr(J):
            issued = min(J, jj + R)
            fx.rocdl.s_waitcnt(vmcnt=DL * (issued - jj - 1))
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    llvm.LoadOp(frag_t, _sk_gep(b_ptr[h], static_byte_offset=sl_off), alignment=16).result
                )
                afs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _sk_gep(a_ptr[h], static_byte_offset=sl_off + fr * FRAG_BYTES), alignment=16
                        ).result
                        for fr in range_constexpr(FR)
                    ]
                )
            if const_expr(jj + R < J):
                issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
            for h in range_constexpr(2):
                for fr in range_constexpr(FR):
                    acc[fr] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [bfs[h], afs[h][fr], as_ir_value(acc[fr]), 0, 0, 0]
                    )

        def red_ptr(w, fr):
            return _sk_gep(lds_base, fx.Index(w) * WAVE_BYTES + fr * _sk_WARP * 16 + fx.Index(lane) * 16)

        for fr in range_constexpr(FR):
            llvm.StoreOp(as_ir_value(acc[fr]), red_ptr(wid, fr), alignment=16)
        gpu.barrier()
        for fr in range_constexpr(FR):
            a_row = fx.Index(m0 + fr * 16 + lr)
            ok = fx.Index(wid) == fr % W
            ok = ok & (a_row < m)
            if const_expr(TME == 8):
                ok = ok & (fx.Index(lr) < 8)
            if ok:
                s_ = llvm.LoadOp(T.vec(4, T.f32), red_ptr(0, fr), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, fr), alignment=16).result
                    s_ = arith.addf(s_, part)
                outv = arith.trunc_f(T.vec(4, T.bf16), s_)
                outi = vector.bitcast(T.vec(2, T.i32), outv)
                off = arith.index_cast(T.i32, (a_row * n + fx.Index(n0 + g * 4)) * 2)
                rocdl.raw_ptr_buffer_store(
                    as_ir_value(outi), as_ir_value(c_rsrc), as_ir_value(off), arith.constant(0, type=T.i32)
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        skw_kernel(A, B, C).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


_sk_LINE_BYTES = 128
_sk_DMA_BYTES_SK = _sk_WARP * 16
# s_memrealtime ticks (100 MHz) a split waits for its partners before handing off its share (FOLD 4 / 5).
_sk_WAIT_TICKS = 2000
# SC0 | SC1, system coherent: the folding wave sees every split's partials.
_sk_CPOL_SYS = 1 | 16
# Buffer descriptor word 3: raw 32-bit data format.
_sk_RSRC_FLAGS = (7 << 12) | (4 << 15)
# Odd multipliers of the launch tag (signed i64).
_sk_TAG_H1 = 0x9E3779B97F4A7C15 - (1 << 64)
_sk_TAG_H2 = 0x632BE59BD9B4E019


def _sk_i32c(value):
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _sk_i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _sk_to_i32(value):
    value = as_ir_value(value)
    return value if value.type == T.i32 else std_arith.IndexCastOp(T.i32, value).result


def _sk_make_rsrc(ptr, num_records):
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<0>"), as_ir_value(fx.Int64(fx.ptrtoint(ptr)))).result
    stride = std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, stride, _sk_i64c(num_records), _sk_i32c(_sk_RSRC_FLAGS)
    ).result


def _sk_aux(cpol):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cpol) if cpol else None


def _sk_bload(rsrc, offset, vec_width, dtype, cpol=0):
    offset = std_arith.MulIOp(_sk_to_i32(offset), _sk_i32c(dtype.width // 8)).result
    return rocdl_d.RawPtrBufferLoadOp(
        ir.VectorType.get([vec_width], dtype), rsrc, offset, _sk_i32c(0), aux=_sk_aux(cpol)
    ).result


def _sk_shl(value, bits):
    return std_arith.ShLIOp(value, _sk_i32c(bits)).result


def _sk_shr(value, bits):
    return std_arith.ShRUIOp(value, _sk_i32c(bits)).result


def _sk_bstore(data, rsrc, offset, cpol=0):
    data = as_ir_value(data)
    offset = std_arith.MulIOp(_sk_to_i32(offset), _sk_i32c(data.type.element_type.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _sk_i32c(0), aux=_sk_aux(cpol))


@functools.cache
def _sk_build_sk(m, n, k, W, TM, TN, S, R, ROT, XG, MT, FOLD, BNT, WM):
    """Split-K over workgroups: workgroup (tile, s) computes the tile's partial over K slice s with its W waves
    split WM x (W / WM) over the tile's rows and columns, all reading one R-slot LDS ring of whole 64-K lines of A
    and B. The S partials of a tile meet in an exchange-arrival tree: each wave stores its partial, the
    second wave of a pair to arrive at a node climbs, and the wave that climbs to the root reads the other planes
    and adds them in a fixed tree, so no workgroup waits on another. Each workgroup starts its K walk at line
    pid * ROT. The MT M-tiles may cover more than m rows: rows at or past m read zero and are not stored. Only XG 0
    (splits of a tile on consecutive ids) is built; FOLD 1 publishes fp32 partials, FOLD 2 partials rounded to their
    top 24 bits, four in three dwords. FOLD 4 / 5 (fp32 / 24-bit) fold by shares instead: each split ORs its bit into
    a launch-tagged arrival word, waits for the full mask (bounded by wall clock), and sums its share of the tile's
    fragment pairs; a split whose wait runs out hands its share to the one completing the mask. BNT 1 loads B
    non-temporally."""
    THREADS = _sk_WARP * W
    FR = TM // 16
    NF = TN // 16
    assert TM % 16 == 0 and TN % 16 == 0 and S in (2, 4) and XG == 0 and FOLD in (1, 2, 4, 5)
    assert n % TN == 0 and k % (S * _sk_LINE_BYTES // 2) == 0
    NB = n // TN
    assert m <= MT * TM
    NT = MT * NB
    KS = k // S
    J = KS // 64
    DA, DB = TM // 8, TN // 8
    LB = (TM + TN) * _sk_LINE_BYTES
    B_OFF = TM * _sk_LINE_BYTES
    RING_BYTES = R * LB
    NFRAG = FR * NF
    WN = W // WM
    assert WM * WN == W and FR % WM == 0 and NF % WN == 0 and DA % W == 0 and DB % W == 0
    FRW, NFW = FR // WM, NF // WN
    DAW, DBW = DA // W, DB // W
    # Waves holding N fragments in pairs store C as 16 B vectors (the B feed permutes rows, below).
    PAIRC = NFW % 2 == 0 and TN % 32 == 0
    assert RING_BYTES <= _sk_LDS_BYTES
    assert (DAW + DBW) * (R - 2) <= 63 and 2 <= R <= J  # vmcnt counts to 63
    # fp32 planes: one per split; then one 8 B word per (tile, node, wave).
    NSLOT = S
    WORD_OFF = NT * NSLOT * NFRAG * _sk_WARP * 16
    # FOLD 4 / 5: one 64-bit arrival word per (tile, wave), each on its own 128 B line.
    FLAG_OFF = WORD_OFF + NT * (S - 1) * W * 8
    FLAG_BYTES = NT * W * 128
    WS_BYTES = FLAG_OFF + FLAG_BYTES
    GRID = NT * S

    @fx.struct
    class SkStorage:
        ops: fx.Array[fx.BFloat16, RING_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def sk_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer):
        a_rsrc = _sk_make_rsrc(A, m * k * 2)
        b_rsrc = _sk_make_rsrc(B, n * k * 2)
        c_rsrc = _sk_make_rsrc(C, m * n * 2)
        ws_rsrc = _sk_make_rsrc(WS, WS_BYTES)

        lds = fx.SharedAllocator().allocate(SkStorage)
        lds_base = fx.to_llvm_ptr(lds.ops.peek().ptr)

        tid = fx.thread_idx.x
        wid = tid // _sk_WARP
        lane = tid % _sk_WARP
        pid = fx.block_idx.x
        s_idx = pid % S
        l = pid // S
        m_tile = l % MT
        n_tile = l // MT
        tile = n_tile * MT + m_tile
        n0 = n_tile * TN
        m0 = m_tile * TM

        wm = wid // WN
        wn = wid % WN
        # Wave w fills the w-th, (w + W)-th, ... 1 KB block of A rows and of B rows of each shared line.
        wave_ptr = _sk_gep(lds_base, rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * 1024)))
        drow = lane // 8
        dchunk = (lane % 8) ^ drow
        k_lane = fx.Index(s_idx * KS + dchunk * 8)
        a_goff = [
            fx.Int32((fx.Index(m0 + (wid + j * W) * 8 + drow) * k + k_lane) * 2) for j in range_constexpr(DAW)
        ]
        def b_col(j):
            # With PAIRC, within each 32-row block LDS row 16q + 4g + v holds column 8g + 4q + v, so a lane's two
            # N fragments of a pair hold 8 adjacent C columns; the LDS swizzle still follows the LDS row.
            lrow = fx.Index((wid + j * W) * 8 + drow)
            if const_expr(not PAIRC):
                return lrow
            x = lrow % 32
            return (lrow - x) + ((x // 4) % 4) * 8 + (x // 16) * 4 + x % 4

        b_goff = [fx.Int32((fx.Index(n0) + b_col(j)) * k + k_lane) * 2 for j in range_constexpr(DBW)]

        def dma(rsrc, lds_ptr, goff, soff, pol=""):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, as_ir_value(goff), as_ir_value(rsrc), as_ir_value(soff)],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen offset:0 sc0{pol} lds",
                "s,v,s,s",
                has_side_effects=True,
            )

        rot = fx.Int32((fx.Index(pid) * ROT) % J)
        pol_b = " nt" if BNT else ""

        def issue_line(jj):
            sl = jj % R
            line = rot + jj
            soff = (line >= J).select(line - J, line) * _sk_LINE_BYTES
            for j in range_constexpr(DAW):
                off = sl * LB + j * W * _sk_DMA_BYTES_SK
                dma(a_rsrc, _sk_gep(wave_ptr, static_byte_offset=off), a_goff[j], soff)
            for j in range_constexpr(DBW):
                off = sl * LB + B_OFF + j * W * _sk_DMA_BYTES_SK
                dma(b_rsrc, _sk_gep(wave_ptr, static_byte_offset=off), b_goff[j], soff, pol_b)

        for jj in range_constexpr(R - 1):
            issue_line(jj)

        lr = lane % 16
        g = lane // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        FRAG_B = 16 * _sk_LINE_BYTES
        a_ptr = [
            _sk_gep(
                lds_base,
                arith.index_cast(T.i64, fx.Index(wm * FRW * FRAG_B + (lr // 8) * _sk_DMA_BYTES_SK + sw[h])),
            )
            for h in range_constexpr(2)
        ]
        b_ptr = [
            _sk_gep(
                lds_base,
                arith.index_cast(
                    T.i64, fx.Index(wn * NFW * FRAG_B + (lr // 8) * _sk_DMA_BYTES_SK + sw[h] + B_OFF)
                ),
            )
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(8, T.bf16)
        NPW = FRW * NFW
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NPW)]
        for jj in range_constexpr(J):
            # Line jj is in once this wave's own DMAs of it have landed and every wave has passed here; the
            # barrier also retires the reads of line jj - 1, whose slot the refill below reuses.
            fx.rocdl.s_waitcnt(vmcnt=(DAW + DBW) * (min(J, jj + R - 1) - jj - 1))
            gpu.barrier()
            if const_expr(jj + R - 1 < J):
                issue_line(jj + R - 1)
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _sk_gep(b_ptr[h], static_byte_offset=sl_off + nf * FRAG_B), alignment=16
                        ).result
                        for nf in range_constexpr(NFW)
                    ]
                )
                afs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _sk_gep(a_ptr[h], static_byte_offset=sl_off + fr * FRAG_B), alignment=16
                        ).result
                        for fr in range_constexpr(FRW)
                    ]
                )
            for h in range_constexpr(2):
                for fr in range_constexpr(FRW):
                    for nf in range_constexpr(NFW):
                        acc[fr * NFW + nf] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [bfs[h][nf], afs[h][fr], as_ir_value(acc[fr * NFW + nf]), 0, 0, 0]
                        )
        frags = [fx.Index((wm * FRW + i // NFW) * NF + wn * NFW + i % NFW) for i in range_constexpr(NPW)]
        sums = acc

        # The launch's tag, dispatch id * H1 + queue address * H2 (both odd): it changes with either input alone,
        # and one queue repeats it only after 2^64 dispatches.
        did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
        qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = llvm.PtrToIntOp(T.i64, qp).result
        tag = std_arith.AddIOp(
            std_arith.MulIOp(did, _sk_i64c(_sk_TAG_H1)).result, std_arith.MulIOp(qpi, _sk_i64c(_sk_TAG_H2)).result
        ).result

        # Exchange arrival: each wave stores its partial, waits for the stores, and lane 0 swaps the launch tag into
        # the wave's word of the tile's node; the wave that reads this launch's tag back arrived second, after its
        # partner's partial was published. Each sum has two operands, so arrival order does not change the bytes.
        ws_i64 = fx.Int64(fx.ptrtoint(WS))

        packed = FOLD in (2, 5)
        plane_dwords = 3 if packed else 4

        def plane_off(slot, i):
            return ((fx.Index(tile * NSLOT + slot) * NFRAG + frags[i]) * _sk_WARP + fx.Index(lane)) * plane_dwords

        def lane_of(v, e):
            return vector.extract(as_ir_value(v), static_position=[e], dynamic_position=[])

        def pack24(v):
            # Round each fp32 to its top 24 bits and pack the four into three dwords.
            u = vector.bitcast(T.vec(4, T.i32), as_ir_value(v))
            t = [_sk_shr(std_arith.AddIOp(lane_of(u, e), _sk_i32c(0x80)).result, 8) for e in range(4)]
            d0 = std_arith.OrIOp(t[0], _sk_shl(t[1], 24)).result
            d1 = std_arith.OrIOp(_sk_shr(t[1], 8), _sk_shl(t[2], 16)).result
            d2 = std_arith.OrIOp(_sk_shr(t[2], 16), _sk_shl(t[3], 8)).result
            return vector.FromElementsOp(T.vec(3, T.i32), [d0, d1, d2]).result

        def unpack24(d):
            d0, d1, d2 = lane_of(d, 0), lane_of(d, 1), lane_of(d, 2)
            t0 = std_arith.AndIOp(d0, _sk_i32c(0xFFFFFF)).result
            t1 = std_arith.OrIOp(_sk_shr(d0, 24), _sk_shl(std_arith.AndIOp(d1, _sk_i32c(0xFFFF)).result, 8)).result
            t2 = std_arith.OrIOp(_sk_shr(d1, 16), _sk_shl(std_arith.AndIOp(d2, _sk_i32c(0xFF)).result, 16)).result
            u = [_sk_shl(t, 8) for t in (t0, t1, t2, _sk_shr(d2, 8))]
            return vector.bitcast(T.vec(4, T.f32), vector.FromElementsOp(T.vec(4, T.i32), u).result)

        def store_planes(slot, vals):
            for i in range_constexpr(NPW):
                _sk_bstore(pack24(vals[i]) if packed else vals[i], ws_rsrc, plane_off(slot, i), cpol=_sk_CPOL_SYS)

        def arrive(node):
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True)
            woff = fx.Int64((fx.Index(tile * (S - 1) + node) * W + fx.Index(wid)) * 8 + WORD_OFF)
            gptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(ws_i64 + woff)).result
            is_l0 = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, _sk_to_i32(lane), _sk_i32c(0)).result
            if_x = scf.IfOp(is_l0, [T.i64], has_else=True)
            with ir.InsertionPoint(if_x.then_block):
                old = llvm.atomicrmw(
                    llvm.AtomicBinOp.xchg, gptr, tag, llvm.AtomicOrdering.monotonic, syncscope="agent"
                )
                scf.YieldOp([old])
            with ir.InsertionPoint(if_x.else_block):
                scf.YieldOp([_sk_i64c(0)])
            old = rocdl.readfirstlane(T.i64, if_x.results[0])
            return std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(old), tag).result

        step = 2 if PAIRC else 1

        def store_c_at(i, vals):
            # Fragments i .. i + step - 1, as one 4- or 8-column vector per lane.
            f = frags[i]
            outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(vals[0])).result
            if const_expr(PAIRC):
                hi = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(vals[1])).result
                outv = vector.ShuffleOp(outv, hi, list(range(8))).result
            a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
            col = fx.Index(n0) + (f % NF) * 16 + fx.Index(g) * 4 * step
            _sk_bstore(outv, c_rsrc, a_row * n + col)

        store_planes(s_idx, sums)
        # The folding wave adds its own partial through the same rounding as the published ones.
        own = [unpack24(pack24(v)) for v in sums] if packed else sums

        def load_frag(slot, i):
            if const_expr(packed):
                return unpack24(_sk_bload(ws_rsrc, plane_off(slot, i), 3, T.i32, cpol=_sk_CPOL_SYS))
            return _sk_bload(ws_rsrc, plane_off(slot, i), 4, T.f32, cpol=_sk_CPOL_SYS)

        def fadd(x, y):
            return std_arith.AddFOp(as_ir_value(x), as_ir_value(y)).result

        def tree(i, lo, width):
            # Fixed-order sum over splits s ^ lo .. s ^ (lo + width - 1) of fragment i, this split's own at 0:
            # xor-neighbours pair first, so the bytes match the tree over split indices whoever sums.
            if const_expr(width == 1):
                return own[i] if lo == 0 else load_frag(s_idx ^ lo, i)
            return fadd(tree(i, lo, width // 2), tree(i, lo + width // 2, width // 2))

        if const_expr(FOLD in (4, 5)):
            MB = 2 * S
            AMASK = (1 << S) - 1
            i32 = T.i32
            zi = _sk_i32c(0)

            def c32(v):
                return _sk_i32c(v)

            def rfl(v):
                return rocdl.readfirstlane(T.i32, v)

            tag_lo = std_arith.ShLIOp(rfl(std_arith.TruncIOp(i32, tag).result), c32(MB)).result
            tag_hi = rfl(std_arith.TruncIOp(i32, std_arith.ShRUIOp(tag, _sk_i64c(32 - MB)).result).result)
            mybit = std_arith.ShLIOp(c32(1), _sk_to_i32(s_idx)).result
            full = c32(AMASK)

            def pack64(lo_, hi_):
                return vector.bitcast(T.vec(1, T.i64), vector.FromElementsOp(T.vec(2, T.i32), [lo_, hi_]).result)

            def as64(lo_, hi_):
                return vector.extract(pack64(lo_, hi_), static_position=[0], dynamic_position=[])

            pub = as64(std_arith.OrIOp(tag_lo, mybit).result, tag_hi)
            fl_rs = _sk_make_rsrc(WS, FLAG_OFF + FLAG_BYTES)
            fline = (fx.Index(tile) * W + fx.Index(wid)) * 128 + FLAG_OFF
            # Lane 0 alone performs the atomics: every other lane's offset is past the descriptor and is dropped.
            is_l0 = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, _sk_to_i32(lane), zi).result
            aoff = std_arith.SelectOp(is_l0, _sk_to_i32(fline), c32(FLAG_OFF + FLAG_BYTES)).result

            def split64(x):
                lo_ = rfl(std_arith.TruncIOp(i32, x).result)
                hi_ = rfl(std_arith.TruncIOp(i32, std_arith.ShRUIOp(x, _sk_i64c(32)).result).result)
                return lo_, hi_

            def atom_or(val):
                return llvm.call_intrinsic(
                    T.i64, "llvm.amdgcn.raw.ptr.buffer.atomic.or.i64", [val, fl_rs, aoff, zi, zi], [], []
                )

            def cmpswap(new_, old_):
                return llvm.call_intrinsic(
                    T.i64,
                    "llvm.amdgcn.raw.ptr.buffer.atomic.cmpswap.i64",
                    [new_, old_, fl_rs, aoff, zi, zi],
                    [],
                    [],
                )

            def band(a_, b_):
                return std_arith.AndIOp(a_, b_).result

            def bor(a_, b_):
                return std_arith.OrIOp(a_, b_).result

            def eq(a_, b_):
                return std_arith.CmpIOp(std_arith.CmpIPredicate.eq, a_, b_).result

            def ne(a_, b_):
                return std_arith.CmpIOp(std_arith.CmpIPredicate.ne, a_, b_).result

            def ours(lo_, hi_):
                # This launch's tag, at least one arrival, and abandons only of splits that arrived.
                arr_ = band(lo_, full)
                ab_ = band(std_arith.ShRUIOp(lo_, c32(S)).result, full)
                lomask = c32(((~((1 << MB) - 1)) & 0xFFFFFFFF) - (1 << 32))
                tag_ok = band(eq(band(lo_, lomask), tag_lo), eq(hi_, tag_hi))
                return band(band(tag_ok, ne(arr_, zi)), eq(band(ab_, arr_), ab_))

            def if_else(cond, then_fn, else_fn, n):
                op = scf.IfOp(cond, [i32] * n, has_else=True)
                with ir.InsertionPoint(op.then_block):
                    scf.YieldOp(then_fn())
                with ir.InsertionPoint(op.else_block):
                    scf.YieldOp(else_fn())
                return list(op.results)

            # Read the word while the plane stores drain; they are acknowledged before this split's bit says
            # they are published.
            w0 = _sk_bload(fl_rs, std_arith.DivUIOp(_sk_to_i32(fline), c32(4)).result, 2, i32, cpol=16)
            w_lo = rfl(vector.extract(w0, static_position=[0], dynamic_position=[]))
            w_hi = rfl(vector.extract(w0, static_position=[1], dynamic_position=[]))
            tagok = ours(w_lo, w_hi)
            zero = band(eq(w_lo, zi), eq(w_hi, zi))
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True)

            def do_or():
                return list(split64(atom_or(pub)))

            def do_claim():
                # A word an earlier launch left: claim it for this launch; a failed claim returns the word a
                # partner claimed, which this split then ORs into.
                r_lo, r_hi = split64(cmpswap(pub, as64(w_lo, w_hi)))
                won = band(eq(r_lo, w_lo), eq(r_hi, w_hi))
                return if_else(won, lambda: [zi, zi], do_or, 2)

            o_lo, o_hi = if_else(bor(tagok, zero), do_or, do_claim, 2)
            otag = ours(o_lo, o_hi)
            arrived = bor(std_arith.SelectOp(otag, band(o_lo, full), zi).result, mybit)
            aband = std_arith.SelectOp(otag, band(std_arith.ShRUIOp(o_lo, c32(S)).result, full), zi).result
            completes = eq(arrived, full)

            def merge(extra):
                # Fragment pairs q with q % S == this split, plus (for the split completing the mask) the pairs
                # of every split that gave up waiting.
                for i0 in range_constexpr(0, NPW, step):
                    q = (i0 // step) % S
                    mine = eq(_sk_to_i32(s_idx), c32(q))
                    if const_expr(extra):
                        mine = bor(mine, ne(band(aband, c32(1 << q)), zi))
                    if_m = scf.IfOp(mine, [], has_else=False)
                    with ir.InsertionPoint(if_m.then_block):
                        store_c_at(i0, [tree(i0 + t, 0, S) for t in range(step)])
                        scf.YieldOp([])

            if_c = scf.IfOp(completes, [], has_else=True)
            with ir.InsertionPoint(if_c.then_block):
                merge(True)
                # Every split has published: the word goes back to zero (lane 0 stores), which the next launch ORs
                # into without a claim; a waiter takes its own bit's absence as complete.
                zeros = vector.FromElementsOp(T.vec(2, T.i32), [zi, zi]).result
                _sk_bstore(zeros, fl_rs, std_arith.DivUIOp(aoff, c32(4)).result, cpol=16)
                scf.YieldOp([])
            with ir.InsertionPoint(if_c.else_block):
                # Wait for the mask to fill, bounded; on timeout hand this split's pairs to the one completing it.
                t0 = llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
                wop = scf.WhileOp([i32], [zi])
                bb = wop.before.blocks.append(i32)
                with ir.InsertionPoint(bb):
                    st = bb.arguments[0]
                    scf.ConditionOp(eq(st, zi), [st])
                ab = wop.after.blocks.append(i32)
                with ir.InsertionPoint(ab):
                    c_lo, c_hi = split64(atom_or(_sk_i64c(0)))
                    done = bor(eq(band(c_lo, mybit), zi), eq(band(c_lo, full), full))
                    now = llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
                    late = std_arith.CmpIOp(
                        std_arith.CmpIPredicate.sgt, std_arith.SubIOp(now, t0).result, _sk_i64c(_sk_WAIT_TICKS)
                    ).result
                    i1 = ir.IntegerType.get_signless(1)
                    true1 = std_arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 1)).result
                    give = band(std_arith.XOrIOp(done, true1).result, late)

                    def abandon():
                        nw = as64(bor(c_lo, std_arith.ShLIOp(mybit, c32(S)).result), c_hi)
                        r_lo, r_hi = split64(cmpswap(nw, as64(c_lo, c_hi)))
                        won = band(eq(r_lo, c_lo), eq(r_hi, c_hi))
                        return [std_arith.SelectOp(won, c32(2), zi).result]

                    def keep():
                        return [std_arith.SelectOp(done, c32(1), zi).result]

                    scf.YieldOp(if_else(give, abandon, keep, 1))
                if_w = scf.IfOp(eq(wop.results[0], c32(1)), [], has_else=False)
                with ir.InsertionPoint(if_w.then_block):
                    merge(False)
                    scf.YieldOp([])
                scf.YieldOp([])
        else:
            def climb(level):
                # Exchange arrival at this level's node; the wave second at the root sums every plane.
                node = (S - (S >> level)) + s_idx // (2 ** (level + 1))
                if_x = scf.IfOp(arrive(node), [], has_else=False)
                with ir.InsertionPoint(if_x.then_block):
                    if const_expr((2 << level) == S):
                        for i0 in range_constexpr(0, NPW, step):
                            store_c_at(i0, [tree(i0 + t, 0, S) for t in range(step)])
                    else:
                        climb(level + 1)
                    scf.YieldOp([])

            climb(0)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, stream: fx.Stream):
        sk_kernel(C, A, B, WS).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, WS_BYTES


# ---------------------------------------------------------------- dispatch

# (n, k, m) -> (builder, args after m, argument order): "abc" launches (a, b, out); "static" launches them as
# static-layout tensors with the kernel arguments preloaded; "band" builds with (m, n, k, *args) and launches
# pointers (out, a, b).
_TABLE = types.MappingProxyType(
    {
        # band: (bn, bk, waves, A stages, first prefetched K tile, stagger, M split, (wm, wn, wk), B stages[,
        # A first]).
        (7168, 768, 60): (_band_build, (32, 128, 8, 4, 5, 3, 0, (2, 2, 2), 5), "band"),
        (7168, 768, 64): (_band_build, (32, 128, 8, 4, 5, 3, 0, (2, 2, 2), 5), "band"),
        (7168, 1536, 32): (_band_build, (32, 128, 4, 6, 9, 0, 0, (1, 2, 2), 5, 1), "band"),
        # whole: (K, TILE_M, TILE_N, waves along M, waves along N, paired 16 B C stores[, ring slots]).
        (7168, 768, 12): (_build_whole, (768, 16, 32, 1, 2, False), "abc"),
        (7168, 768, 16): (_build_whole, (768, 16, 32, 1, 2, False), "static"),
        (7168, 768, 96): (_build_whole, (768, 32, 64, 1, 2, True, 5), "static"),
        (7168, 768, 112): (_build_whole, (768, 64, 64, 2, 2, True, 5), "static"),
        (7168, 512, 7): (_build_whole, (512, 16, 64, 1, 2, True), "abc"),
        (7168, 512, 14): (_build_whole, (512, 16, 64, 1, 2, True), "abc"),
        (7168, 512, 21): (_build_whole, (512, 32, 32, 2, 2, False), "abc"),
        (7168, 512, 28): (_build_whole, (512, 32, 32, 2, 2, False), "abc"),
        (7168, 512, 35): (_build_whole, (512, 32, 64, 1, 2, True), "abc"),
        (7168, 512, 42): (_build_whole, (512, 32, 64, 1, 2, True), "abc"),
        (7168, 512, 49): (_build_whole, (512, 32, 64, 1, 2, True), "abc"),
        (7168, 512, 56): (_build_whole, (512, 32, 64, 1, 2, True), "abc"),
        (7168, 512, 70): (_build_whole, (512, 48, 64, 1, 2, True, 5), "static"),
        (7168, 512, 84): (_build_whole, (512, 48, 64, 1, 2, True, 5), "static"),
        (7168, 512, 98): (_build_whole, (512, 64, 64, 2, 2, True, 5), "static"),
    }
)


# n=3648, k=7168: m -> (builder, args after (m, n, k)). skw: (W, TN, R, TM, TME, ROT, XG, BNT); sk: (W, TM, TN, S, R,
# ROT, XG, MT, FOLD, BNT, WM): XG 0 linear tile order, FOLD 1 / 2 exchange-arrival and 4 / 5 share fold on fp32 / 24-bit
# partials, BNT 1 non-temporal B loads, WM the waves along M of the shared ring.
_N3648 = types.MappingProxyType(
    {
        8: ("skw", (4, 16, 8, 16, 8, 0, 0, 1)),
        16: ("sk", (2, 16, 32, 2, 8, 5, 0, 1, 1, 1, 1)),
        24: ("sk", (4, 32, 64, 4, 6, 5, 0, 1, 1, 1, 2)),
        32: ("sk", (4, 32, 64, 4, 6, 5, 0, 1, 1, 1, 2)),
        40: ("sk", (2, 48, 64, 4, 6, 0, 0, 1, 4, 1, 1)),
        48: ("sk", (2, 48, 64, 4, 6, 0, 0, 1, 4, 1, 1)),
        56: ("sk", (4, 64, 64, 4, 6, 0, 0, 1, 2, 1, 2)),
        64: ("sk", (8, 64, 64, 4, 6, 5, 0, 1, 2, 1, 4)),
        80: ("sk", (4, 96, 64, 4, 4, 5, 0, 1, 5, 1, 2)),
        96: ("sk", (4, 96, 64, 4, 4, 5, 0, 1, 5, 1, 2)),
        112: ("sk", (4, 128, 64, 4, 4, 5, 0, 1, 5, 1, 2)),
        120: ("sk", (4, 128, 64, 4, 4, 3, 0, 1, 5, 1, 2)),
        160: ("sk", (4, 160, 64, 4, 5, 0, 0, 1, 5, 1, 2)),
        200: ("sk", (4, 224, 64, 4, 3, 5, 0, 1, 5, 1, 2)),
        240: ("sk", (4, 256, 64, 4, 3, 3, 0, 1, 5, 1, 2)),
    }
)

# Preload kernel arguments into user SGPRs: bare pointers (sk) and static-layout tensors ("static") lower to plain
# pointers, all of them preloaded.
_COMPILE_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


def _ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


@functools.cache
def _launcher(n, k, m):
    """(launch, mode, workspace bytes) for a shape, or None. mode: "abc" launches (a, b, out) as tensors, "static"
    as static-layout tensors with preloaded arguments, "band" pointers (out, a, b), "sk" (out, a, b, workspace)."""
    if n == 3648 and k == 7168 and m in _N3648:
        kind, cfg = _N3648[m]
        if kind == "skw":
            return flyc.compile[_COMPILE_HINTS](_sk_build_skw(m, n, k, *cfg)), "static", 0
        launch, ws_bytes = _sk_build_sk(m, n, k, *cfg)
        return flyc.compile[_COMPILE_HINTS](launch), "sk", ws_bytes
    entry = _TABLE.get((n, k, m))
    if entry is None:
        return None
    builder, args, order = entry
    if order == "band":
        return flyc.compile[_BAND_HINTS](builder(m, n, k, *args)), order, 0
    if order == "static":
        return flyc.compile[_COMPILE_HINTS](builder(m, *args)), order, 0
    return builder(m, *args), order, 0


def run(*, a, b, trans_b, bias, out_dtype, out):
    entry = None
    if (
        trans_b
        and bias is None
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        entry = _launcher(b.shape[0], a.shape[1], a.shape[0])
    if entry is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out.add_(bias)
        return
    launch, mode, ws_bytes = entry
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    if mode == "abc":
        launch(a, b, out, stream=stream)
    elif mode == "band":
        launch(_ptr_arg(out), _ptr_arg(a), _ptr_arg(b), stream)
    elif mode == "static":
        launch(
            flyc.from_torch_tensor(a, assumed_align=16),
            flyc.from_torch_tensor(b, assumed_align=16),
            flyc.from_torch_tensor(out, assumed_align=16),
            stream=stream,
        )
    else:
        # Scratch for this call only: every plane is written before it is read, and a node word counts only
        # when it holds this launch's tag, so old contents never count.
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=a.device)
        launch(_ptr_arg(out), _ptr_arg(a), _ptr_arg(b), _ptr_arg(ws), stream)
