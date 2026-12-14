"""fp8 paged MQA logits (DeepSeek-V4 indexer), 32 heads, 64-token preshuffled pages, in FlyDSL for gfx950.

Both paths read a page's 8 KiB of preshuffled fp8 keys straight into MFMA B operands (two dwordx4 per lane per
16-token tile), multiply them by a request's query (A operands) with 16x16x128 fp8 MFMAs, apply relu, the per-head
weights and the per-token scale, reduce over heads across the four lane groups and store one fp32 logit per lane.
Tokens past a request's context are written as -inf; out-of-pool page ids read page 0.

Request-major (small batches): one single-wave workgroup owns a contiguous run of whole pages of one request, with
the next page's keys in flight while the current page is computed; the last page's prefetch points past the pool so
it reads nothing, and up to two requests the keys are loaded non-temporally.

Page-major (large batches, where requests share many physical pages): each 8-wave workgroup owns a range of
physical pages.  It scans the whole block table, compacts the entries naming its pages into per-wave LDS lists
(ballot + mbcnt), counting-sorts them by page, and gives each wave an equal share of the sorted references, a page
load weighing as several references; a wave issues its first page's keys before the lists are scattered, loads
each page of its share once and computes the share's references to it, prefetching the next page's keys and the
next reference's query.  Every weight and context length is staged in LDS, and so is every query (in A-operand
lane order) when it fits: next to the lists up to 24 requests, or, up to 36, held in registers through the scan and
written over the dead scan lists after the scatter; a reference then reads no global memory.  Past that, the first
requests' queries that fit are staged late, and each page's references are sorted LDS-query first, the rest reading
their query from global memory; the first of those has its query issued with the page's key prefetch, a page ahead,
and is computed first.  Every prologue global load is issued before the first one is waited on.  Keys are loaded non-temporally, and a wave's last-page prefetch points past the pool so it reads nothing.  From 24 requests a first kernel buckets the block
table instead: each of its workgroups sorts one slice by owning workgroup in LDS and writes the sorted slice and
per-owner segments to scratch, and each page-major workgroup gathers its segments rather than scanning the table.  The current page's keys
are re-defined before the reference loop so the compiler does not drain the key prefetch there.  Where every
query is in LDS, a wave walks its pages two per iteration so the two key register sets alternate and no copy waits
on a key load before the next prefetch is issued, and each logit is stored one reference late, a page's last one
after the next page's keys are issued, so waiting on a page's keys leaves that store in flight.  The next
reference's LDS query is read after the current one's MFMAs, so the two query register sets need not overlap.  Head sums
are reduced across lane groups with permlane swaps.  A workgroup whose lists overflow recomputes all of its entries
one at a time, so every table is handled.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

Vec = fx.Vector

N_HEADS = 32
HEAD_DIM = 128
PAGE = 64
ROW_BYTES = HEAD_DIM + 4
PAGE_BYTES = PAGE * ROW_BYTES  # 8448
KEY_BYTES = PAGE * HEAD_DIM  # 8192
TILE_BYTES = 16 * HEAD_DIM  # one 16-token group: [8 d-groups][16 tokens][16 d]
M_TILES = N_HEADS // 16
N_TILES = PAGE // 16
THREADS = 64
_NEUTRAL_E8M0 = 0x7F7F7F7F
_BUFFER_FLAGS = (7 << 12) | (4 << 15)  # CDNA raw buffer V# word 3
COMPILE_HINTS = {"waves_per_eu": 2, "fast_fp_math": True}
# Resident single-wave workgroups the grid is sized against: 256 CUs x 4 SIMDs x waves per SIMD.
TARGET_WAVES = 256 * 4 * 2
# Page-major path: one workgroup per CU, at most MAX_OWNED pages each, LIST_CAP listed references per workgroup.
N_CUS = 256
P_THREADS = 512
MAX_OWNED = 256
SCAN_UNROLL = 4
# Listed references per workgroup, by threads per workgroup (12 or 8 waves), and with queries staged late.
LIST_CAP_T768 = 3072
LIST_CAP_T512 = 2048
LIST_CAP_LATE = 1536
LDS_BYTES = 163840
# A sorted reference is (owned page << ITEM_BITS) | block-table entry index.
ITEM_BITS = 23
ITEM_MASK = (1 << ITEM_BITS) - 1
PAGE_MAJOR_MIN_BATCH = 8
# Page-major: a page load weighs as many references when the sorted references are split among the waves.
PAGE_WEIGHT = 5
# Page-major batches from this one bucket the block table by owner in a first kernel.
BUCKET_MIN_BATCH = 24
N_SLICES = 256
BK_THREADS = 256
# Hybrid query staging: 0 issues the next page's keys first, 1 after the global-query references.
HYBRID_ORDER = 0
# Page-major key loads stream each page once: non-temporal (gfx950 cache-policy nt bit).
KEY_CPOL = 2
OUT_CPOL = 0
# Request-major key loads are non-temporal up to this batch (larger ones reuse pages across requests in L2).
RM_KEY_CPOL = 2
NT_RM_MAX_BATCH = 2
# Page-major batches up to this one run 12 waves per workgroup.
LDS_Q_MAX_BATCH = 48
# Threads of a page-major workgroup: 3 waves per SIMD when the queries are in LDS, else 2.
P_THREADS_LDS_Q = 768


def _unwrap(v):
    if hasattr(v, "ir_value") and not isinstance(v, ir.Value):
        return v.ir_value()
    return v


def _base_i64(t):
    raw = extract_to_ir_values(t)[0]
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    return fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)


def _rsrc(t, nbytes):
    ptr_type = fx.PointerType.get(T.i8, fx.AddressSpace.Generic, 1)
    base_ptr = fx.to_llvm_ptr(fx.inttoptr(ptr_type, _unwrap(_base_i64(t))))
    return fx.rocdl.make_buffer_rsrc(
        ir.Type.parse("!llvm.ptr<8>"),
        base_ptr,
        fx.Int16(0).ir_value(),
        fx.Int64(min(int(nbytes), 0xFFFFFFFF)).ir_value(),
        fx.Int32(_BUFFER_FLAGS).ir_value(),
    )


def _aux(v=0):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), v)


def _load(rsrc, byte_off, n, dtype=None, cpol=0):
    """Vector buffer load of ``n`` dwords at a byte offset."""
    elem = T.i32 if dtype is None else dtype
    ty = elem if n == 1 else ir.VectorType.get([n], elem)
    return fx.rocdl.raw_ptr_buffer_load(
        ty, rsrc, fx.Int32(byte_off).ir_value(), fx.Int32(0).ir_value(), aux=_aux(cpol)
    )


def _sload(rsrc, byte_off):
    """Wave-uniform dword load into an SGPR."""
    i128 = ir.IntegerType.get_signless(128)
    v4 = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    r4 = llvm.bitcast(v4, llvm.ptrtoint(i128, _unwrap(rsrc)))
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.s.buffer.load.i32",
            [r4, fx.Int32(byte_off).ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


def _store_f32(rsrc, byte_off, value, cpol=0):
    fx.rocdl.raw_ptr_buffer_store(
        _unwrap(fx.Float32(value)), rsrc, fx.Int32(byte_off).ir_value(), fx.Int32(0).ir_value(), aux=_aux(cpol)
    )


def _fence(v):
    """Re-define a register value through an empty inline asm: the load producing it is waited on here, and a
    loop that uses the result no longer sees a register loaded outside it (which, on a target without a store
    counter, makes the compiler drain vmcnt in the loop preheader, i.e. wait for the key prefetch just issued)."""
    raw = _unwrap(v)
    return llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=False)


def _pin(v):
    """Re-define a loaded register in place through a side-effecting empty inline asm, so the load stays where it
    was issued (not sunk into the branch that consumes it) and is waited on here, after later loads were issued."""
    raw = _unwrap(v)
    return llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)


def _lds_load(ptr, n, elem):
    return llvm.load(ir.VectorType.get([n], elem), fx.to_llvm_ptr(ptr), alignment=16)


def _lds_store(ptr, value):
    llvm.store(_unwrap(value), fx.to_llvm_ptr(ptr), alignment=16)


def _cat(lo, hi):
    return Vec(lo).shuffle(Vec(hi), list(range(8)))


def _swap(width, a, b):
    """v_permlane{16,32}_swap: exchange the upper ``width`` lanes of each 2*width group of ``a`` with the lower
    ``width`` lanes of ``b``."""
    i1 = ir.IntegerType.get_signless(1)
    no = llvm.mlir_constant(ir.IntegerAttr.get(i1, 0))
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    ai = llvm.bitcast(T.i32, _unwrap(fx.Float32(a)))
    bi = llvm.bitcast(T.i32, _unwrap(fx.Float32(b)))
    st = llvm.call_intrinsic(pair, f"llvm.amdgcn.permlane{width}.swap", [ai, bi, no, no], [], [])
    x = fx.Float32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, st, [0])))
    y = fx.Float32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, st, [1])))
    return x, y


def _reduce_tiles(sums):
    """sums[t]: this lane's partial over its 4-head group for tile t's token (lane % 16).  Returns, in lane
    group g, the sum over all four groups of tile g, by a transpose-reduce: 2 permlane32 + 1 permlane16 swaps."""
    x0, y0 = _swap(32, sums[0], sums[2])
    x1, y1 = _swap(32, sums[1], sums[3])
    a = x0 + y0  # lanes 0-31: tile 0, lanes 32-63: tile 2
    b = x1 + y1  # lanes 0-31: tile 1, lanes 32-63: tile 3
    p, q = _swap(16, a, b)
    return p + q


def _mfma(a_pack, b_pack):
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
    a = fx.make_rmem_tensor(8, fx.Int32)
    a.store(Vec(a_pack))
    b = fx.make_rmem_tensor(8, fx.Int32)
    b.store(Vec(b_pack))
    c = fx.make_rmem_tensor(4, fx.Float32)
    c.store(Vec.filled(4, 0.0, fx.Float32))
    ident = fx.Int32(_NEUTRAL_E8M0)
    fx.gemm(atom, c, a, b, c, scale_a=ident, scale_b=ident)
    return Vec(c.load())


@functools.cache
def _compile(batch, n_pages, max_blocks, max_seq_len):
    row_pages = (max_seq_len + PAGE - 1) // PAGE
    chunks = max(1, min(row_pages, TARGET_WAVES // batch))
    per = row_pages // chunks
    rem = row_pages % chunks
    grid = batch * chunks
    kv_bytes = n_pages * PAGE_BYTES
    if kv_bytes >= 2**31:
        raise ValueError("key pool too large for 32-bit buffer offsets")
    q_bytes = batch * N_HEADS * HEAD_DIM
    w_bytes = batch * N_HEADS * 4
    bt_bytes = batch * max_blocks * 4
    out_bytes = batch * max_seq_len * 4
    key_cpol = RM_KEY_CPOL if batch <= NT_RM_MAX_BATCH else 0
    name = f"fp8_paged_mqa_logits_h32_p64_b{batch}_c{chunks}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        W: fx.Tensor,
        CTX: fx.Tensor,
        BT: fx.Tensor,
        OUT: fx.Tensor,
    ):
        lane = fx.Int32(fx.thread_idx.x)
        l16 = lane % 16
        g = lane // 16
        wid = fx.Int32(fx.block_idx.x)
        r = wid // chunks
        c = wid % chunks
        lo = c * per + (c <= rem).select(c, fx.Int32(rem))
        cnt = fx.Int32(per) + (c < rem).select(fx.Int32(1), fx.Int32(0))
        hi = lo + cnt

        q_rs = _rsrc(Q, q_bytes)
        kv_rs = _rsrc(KV, kv_bytes)
        w_rs = _rsrc(W, w_bytes)
        ctx_rs = _rsrc(CTX, batch * 4)
        bt_rs = _rsrc(BT, bt_bytes)
        out_rs = _rsrc(OUT, out_bytes)

        bt_row = r * (max_blocks * 4)

        # Positions past the context are written as -inf whatever keys they load, so only the pool range guards
        # the key address and the first loads wait on no context length.
        def page_id(pos):
            safe = (pos < max_blocks - 1).select(pos, fx.Int32(max_blocks - 1))
            pid = _sload(bt_rs, bt_row + safe * 4)
            ok = (pid >= 0) & (pid < n_pages)
            return ok.select(pid, fx.Int32(0))

        # pb: a page's byte offset, or kv_bytes (past num_records: the loads return zeros and read nothing).
        def load_page(pb):
            base = pb + g * 512 + l16 * 16
            vs = []
            for t in range_constexpr(N_TILES):
                vs.append(_load(kv_rs, base + t * TILE_BYTES, 4, cpol=key_cpol))
                vs.append(_load(kv_rs, base + t * TILE_BYTES + 256, 4, cpol=key_cpol))
            vs.append(_load(kv_rs, pb + KEY_BYTES + lane * 4, 1, T.f32, cpol=key_cpol))
            return vs

        # Query A operands: head mi*16 + l16, dims [32 g, 32 g + 32).
        q_base = r * (N_HEADS * HEAD_DIM) + l16 * HEAD_DIM + g * 32
        a_packs = []
        w_frags = []
        for mi in range_constexpr(M_TILES):
            qb = q_base + mi * 16 * HEAD_DIM
            a_packs.append(_cat(_load(q_rs, qb, 4), _load(q_rs, qb + 16, 4)))
            w_frags.append(Vec(_load(w_rs, r * (N_HEADS * 4) + (mi * 16 + g * 4) * 4, 4, T.f32)))

        last = hi - 1
        first = load_page(page_id(lo) * PAGE_BYTES)
        nxt = (lo + 1 < last).select(lo + 1, last)
        init = first + [page_id(nxt)]
        ctx = _sload(ctx_rs, r * 4)
        out_row = r * (max_seq_len * 4)
        zero = fx.Float32(0.0)
        ninf = fx.Float32(float("-inf"))

        for pos, state in range(lo, hi, fx.Int32(1), init=init):
            pos = fx.Int32(pos)
            cur = state[: 2 * N_TILES + 1]
            pid_next = fx.Int32(state[2 * N_TILES + 1])
            pre = load_page((pos + 1 < hi).select(pid_next * PAGE_BYTES, fx.Int32(kv_bytes)))
            p2 = (pos + 2 < last).select(pos + 2, last)
            pid_nn = page_id(p2)

            sums = []
            for t in range_constexpr(N_TILES):
                b_pack = _cat(cur[2 * t], cur[2 * t + 1])
                total = zero
                for mi in range_constexpr(M_TILES):
                    sc = _mfma(a_packs[mi], b_pack)
                    for ii in range_constexpr(4):
                        total = total + fx.Float32(sc[ii]).maximumf(zero) * fx.Float32(w_frags[mi][ii])
                sums.append(total)
            val = _reduce_tiles(sums)
            val = val * fx.Float32(cur[2 * N_TILES])
            col = pos * PAGE + lane
            val = (col < ctx).select(val, ninf)
            if col < max_seq_len:
                _store_f32(out_rs, out_row + col * 4, val)
            yield pre + [pid_nn]

    @flyc.jit
    def launch(Q, KV, W, CTX, BT, OUT, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        kernel(Q, KV, W, CTX, BT, OUT).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints = dict(COMPILE_HINTS)
    return launch


def _rfl(v):
    """Wave-uniform copy of a value every lane holds alike."""
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _unwrap(fx.Int32(v))))


def _mbcnt(mask):
    """Number of set bits of a 64-lane mask below this lane."""
    lo32 = llvm.trunc(T.i32, mask, [])
    hi32 = llvm.trunc(T.i32, llvm.lshr(mask, fx.Int64(32).ir_value()), [])
    m = llvm.call_intrinsic(T.i32, "llvm.amdgcn.mbcnt.lo", [lo32, fx.Int32(0).ir_value()], [], [])
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.mbcnt.hi", [hi32, m], [], []))


def _popc(mask):
    return fx.Int32(llvm.trunc(T.i32, llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [mask], [], []), []))


def _store_i32(rsrc, byte_off, value):
    fx.rocdl.raw_ptr_buffer_store(
        _unwrap(fx.Int32(value)), rsrc, fx.Int32(byte_off).ir_value(), fx.Int32(0).ir_value(), aux=_aux()
    )


def _paged_geometry(n_pages):
    groups = max(N_CUS, -(-n_pages // MAX_OWNED))
    return groups, -(-n_pages // groups)


@functools.cache
def _compile_bucket(batch, n_pages, max_blocks):
    """Bucketing pass: workgroup s sorts slice s of the flattened block table by owning page-major workgroup in
    LDS, writes the sorted slice and, for every owner, the slice's (start, count) segment."""
    groups, owned = _paged_geometry(n_pages)
    total = batch * max_blocks
    sl = -(-total // N_SLICES)
    rounds = -(-sl // BK_THREADS)
    bpl = -(-groups // 64)
    name = f"fp8_paged_mqa_logits_h32_p64_bucket_b{batch}_s{sl}_g{groups}"

    @flyc.kernel(name=name, known_block_size=[BK_THREADS, 1, 1])
    def kernel(BT: fx.Tensor, ITEMS: fx.Tensor, SEG: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        s = fx.Int32(fx.block_idx.x)
        bt_rs = _rsrc(BT, total * 4)
        it_rs = _rsrc(ITEMS, N_SLICES * sl * 4)
        seg_rs = _rsrc(SEG, groups * N_SLICES * 8)
        alloc = fx.SharedAllocator()
        s_h = alloc.allocate(fx.Array[fx.Int32, bpl * 64]).peek().ptr
        s_st = alloc.allocate(fx.Array[fx.Int32, bpl * 64]).peek().ptr
        s_fl = alloc.allocate(fx.Array[fx.Int32, bpl * 64]).peek().ptr
        s_e = alloc.allocate(fx.Array[fx.Int32, rounds * BK_THREADS]).peek().ptr
        wg_scope = fx.rocdl.SyncScope.Workgroup
        for rd in range_constexpr(-(-(bpl * 64) // BK_THREADS)):
            o = rd * BK_THREADS + tid
            if o < bpl * 64:
                (s_h + o).store(fx.Int32(0))
        fx.gpu.barrier()
        base = s * sl
        n_sl = fx.Int32(total) - base
        n_sl = (n_sl < sl).select(n_sl, fx.Int32(sl))
        vals = []
        for rd in range_constexpr(rounds):
            j = rd * BK_THREADS + tid
            ok = j < n_sl
            e = base + j
            pid = fx.Int32(_load(bt_rs, ok.select(e, fx.Int32(0)) * 4, 1))
            okp = (pid >= 0) & (pid < n_pages)
            pc = okp.select(pid, fx.Int32(0))
            own = pc // owned
            item = ((pc - own * owned) << ITEM_BITS) | e
            vals.append((ok, own, item))
        for ok, own, item in vals:
            if ok:
                fx.llvm.atomic_add(s_h + own, fx.Int32(1), syncscope=wg_scope)
        fx.gpu.barrier()
        if tid < 64:
            cs = []
            for j in range_constexpr(bpl):
                cs.append((s_h + (lane * bpl + j)).load())
            own_sum = cs[0]
            for j in range_constexpr(1, bpl):
                own_sum = own_sum + cs[j]
            incl = own_sum
            for d in (1, 2, 4, 8, 16, 32):
                t = fx.Int32(fx.gpu.shuffle_up(incl, d, 64))
                incl = incl + (lane >= d).select(t, fx.Int32(0))
            run_off = incl - own_sum
            for j in range_constexpr(bpl):
                (s_st + (lane * bpl + j)).store(run_off)
                (s_fl + (lane * bpl + j)).store(run_off)
                run_off = run_off + cs[j]
        fx.gpu.barrier()
        for ok, own, item in vals:
            if ok:
                dst = fx.llvm.atomic_add(s_fl + own, fx.Int32(1), syncscope=wg_scope)
                (s_e + dst).store(item)
        fx.gpu.barrier()
        for rd in range_constexpr(rounds):
            j = rd * BK_THREADS + tid
            if j < n_sl:
                _store_i32(it_rs, (base + j) * 4, (s_e + j).load())
        for rd in range_constexpr(-(-groups // BK_THREADS)):
            o = rd * BK_THREADS + tid
            if o < groups:
                _store_i32(seg_rs, (o * N_SLICES + s) * 8, (s_st + o).load())
                _store_i32(seg_rs, (o * N_SLICES + s) * 8 + 4, (s_h + o).load())

    @flyc.jit
    def launch(BT, ITEMS, SEG, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        kernel(BT, ITEMS, SEG).launch(grid=(N_SLICES, 1, 1), block=(BK_THREADS, 1, 1), stream=stream)

    launch.compile_hints = dict(COMPILE_HINTS)
    return launch, sl, groups


@functools.cache
def _compile_paged(batch, n_pages, max_blocks, max_seq_len, p_threads, bucketed):
    """Page-major variant: each workgroup owns a range of physical pages, buckets the block-table entries that
    name them in LDS, and streams each touched page's keys once against all of its references."""
    groups, owned = _paged_geometry(n_pages)
    total = batch * max_blocks
    sl = -(-total // N_SLICES)
    n_vec = -(-total // 4)
    P_THREADS = p_threads
    P_WAVES = p_threads // 64
    scan_iters = -(-n_vec // (P_THREADS * SCAN_UNROLL))
    kv_bytes = n_pages * PAGE_BYTES
    if kv_bytes >= 2**31:
        raise ValueError("key pool too large for 32-bit buffer offsets")
    q_bytes = batch * N_HEADS * HEAD_DIM
    w_bytes = batch * N_HEADS * 4
    bt_bytes = total * 4
    out_bytes = batch * max_seq_len * 4
    q_chunks = batch * (N_HEADS * HEAD_DIM // 16)
    q_lds_bytes = batch * N_HEADS * HEAD_DIM
    fixed_lds = 5 * 256 * 4 + P_WAVES * 4 + 16 + batch * N_HEADS * 4 + batch * 4 + 256
    # Queries in LDS: "early" stages them next to the lists before the scan; "late" holds them in registers
    # through the scan and writes them over the dead scan lists after the scatter.
    cap = LIST_CAP_T768 if P_WAVES == 12 else LIST_CAP_T512
    lds_q = q_lds_bytes + fixed_lds + 2 * cap * 4 <= LDS_BYTES
    late_q = False
    if not lds_q:
        cap = LIST_CAP_LATE
        late_q = q_lds_bytes + fixed_lds + cap * 4 <= LDS_BYTES and q_lds_bytes >= cap * 4
    # Hybrid: the first n_lq requests' queries are staged late in LDS, the others' are read from global memory;
    # each page's references are sorted LDS-query first.
    n_lq = 0
    if not lds_q and not late_q:
        n_lq = (LDS_BYTES - fixed_lds - cap * 4 - 256 * 4) // 4096
        if n_lq < 1 or n_lq * 4096 < cap * 4:
            n_lq = 0
    hybrid = n_lq > 0
    cap_w = cap // P_WAVES
    any_q = lds_q or late_q
    q_chunks_st = n_lq * 256 if hybrid else q_chunks
    name = f"fp8_paged_mqa_logits_h32_p64_pagemajor_b{batch}_g{groups}_t{p_threads}_l{int(lds_q)}{int(late_q)}"
    if hybrid:
        name += f"_h{n_lq}"
    if bucketed:
        name += "_k"

    @flyc.kernel(name=name, known_block_size=[P_THREADS, 1, 1])
    def kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        W: fx.Tensor,
        CTX: fx.Tensor,
        BT: fx.Tensor,
        OUT: fx.Tensor,
        ITEMS: fx.Tensor,
        SEG: fx.Tensor,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        wave = _rfl(tid // 64)
        l16 = lane % 16
        g = lane // 16
        wg = fx.Int32(fx.block_idx.x)
        p0 = wg * owned
        rest = fx.Int32(n_pages) - p0
        n_own = (rest < owned).select(rest, fx.Int32(owned))
        n_own = (n_own > 0).select(n_own, fx.Int32(0))

        q_rs = _rsrc(Q, q_bytes)
        kv_rs = _rsrc(KV, kv_bytes)
        w_rs = _rsrc(W, w_bytes)
        ctx_rs = _rsrc(CTX, batch * 4)
        bt_rs = _rsrc(BT, bt_bytes)
        out_rs = _rsrc(OUT, out_bytes)

        alloc = fx.SharedAllocator()
        if fx.const_expr(any_q):
            s_q = alloc.allocate(fx.Array[fx.Int32, batch * (N_HEADS * HEAD_DIM // 4)]).peek().ptr
        if fx.const_expr(hybrid):
            s_q = alloc.allocate(fx.Array[fx.Int32, n_lq * (N_HEADS * HEAD_DIM // 4)]).peek().ptr
            s_back = alloc.allocate(fx.Array[fx.Int32, 256]).peek().ptr
        s_w = alloc.allocate(fx.Array[fx.Float32, batch * N_HEADS]).peek().ptr
        s_ctx = alloc.allocate(fx.Array[fx.Int32, batch]).peek().ptr
        s_cnt = alloc.allocate(fx.Array[fx.Int32, 256]).peek().ptr
        s_off = alloc.allocate(fx.Array[fx.Int32, 256]).peek().ptr
        s_fill = alloc.allocate(fx.Array[fx.Int32, 256]).peek().ptr
        s_pages = alloc.allocate(fx.Array[fx.Int32, 256]).peek().ptr
        s_tidx = alloc.allocate(fx.Array[fx.Int32, 256]).peek().ptr
        s_wcnt = alloc.allocate(fx.Array[fx.Int32, P_WAVES]).peek().ptr
        s_tot = alloc.allocate(fx.Array[fx.Int32, 4]).peek().ptr
        if fx.const_expr(late_q or hybrid):
            u_item = s_q
        else:
            u_item = alloc.allocate(fx.Array[fx.Int32, cap]).peek().ptr
        o_item = alloc.allocate(fx.Array[fx.Int32, cap]).peek().ptr
        wg_scope = fx.rocdl.SyncScope.Workgroup

        # Stage every request's query in the order a lane reads its A operands: 16 B per lane at
        # r*4096 + (mi*2 + half)*1024 + lane*16; and always the weights and context lengths.
        # Every prologue global load is issued before the first LDS store waits on one, in the order they are
        # consumed: weights and context lengths (out-of-range lanes read zeros), then the early-staged queries,
        # then the first scan block or this workgroup's segments, which stay in flight through the barrier.
        w_vals = []
        for rd in range_constexpr(-(-(batch * (N_HEADS // 4)) // P_THREADS)):
            cw = rd * P_THREADS + tid
            w_vals.append((cw, _load(w_rs, cw * 16, 4, T.f32)))
        ctx_val = fx.Int32(_load(ctx_rs, tid * 4, 1))
        fx.rocdl.sched_barrier(0)

        def load_q():
            vs = []
            for rd in range_constexpr(-(-q_chunks_st // P_THREADS)):
                cq = rd * P_THREADS + tid
                rq = cq // 256
                sub = cq % 256
                mh = sub // 64
                ln = sub % 64
                goff = rq * 4096 + (mh // 2) * 2048 + (ln % 16) * 128 + (ln // 16) * 32 + (mh % 2) * 16
                vs.append((cq, _load(q_rs, goff, 4)))
            return vs

        def scan_load(it):
            vs = []
            for j in range_constexpr(SCAN_UNROLL):
                v4 = (fx.Int32(it) * SCAN_UNROLL + j) * P_THREADS + tid
                vs.append(_load(bt_rs, v4 * 16, 4))
            return vs

        def seg_load():
            seg_rs_ = _rsrc(SEG, groups * N_SLICES * 8)
            ss_, cs_ = [], []
            for j in range_constexpr(4):
                sg = wg * N_SLICES + tid * 4 + j
                off = (tid < 64).select(sg * 8, fx.Int32(groups * N_SLICES * 8))
                ss_.append(fx.Int32(_load(seg_rs_, off, 1)))
                cs_.append(fx.Int32(_load(seg_rs_, off + 4, 1)))
            return ss_, cs_

        staged = []
        if fx.const_expr(any_q or hybrid):
            if fx.const_expr(lds_q):
                staged = load_q()
                fx.rocdl.sched_barrier(0)
        if fx.const_expr(bucketed):
            seg_ss, seg_cs = seg_load()
        else:
            scan0 = scan_load(fx.Int32(0))
        if fx.const_expr((any_q or hybrid) and not lds_q):
            staged = load_q()
        w_vals = [(cw, _pin(v)) for cw, v in w_vals]
        ctx_val = fx.Int32(_pin(ctx_val))
        for cw, v in w_vals:
            if cw < batch * (N_HEADS // 4):
                _lds_store(s_w + cw * 4, v)
        if tid < batch:
            (s_ctx + tid).store(ctx_val)
        if fx.const_expr(lds_q):
            for cq, v in staged:
                if cq < q_chunks:
                    _lds_store(s_q + cq * 4, v)
        if tid < 256:
            (s_cnt + tid).store(fx.Int32(0))
        if tid == 0:
            s_tot.store(fx.Int32(0))
        fx.gpu.barrier()

        # ---- scan: every block-table entry whose page this workgroup owns goes to its wave's list ----
        def owner_lp(pid):
            ok = (pid >= 0) & (pid < n_pages)
            return ok.select(pid, fx.Int32(0)) - p0

        w_base = wave * cap_w

        def scan(general):
            # Only workgroup 0 owns page 0, the page out-of-pool ids and the zero-filled tail stand in for.
            init = scan0 + [fx.Int32(0)]
            for it, state in range(fx.Int32(0), fx.Int32(scan_iters), fx.Int32(1), init=init):
                it = fx.Int32(it)
                nit = (it + 1 < scan_iters).select(it + 1, fx.Int32(scan_iters - 1))
                pre = scan_load(nit)
                wn = fx.Int32(state[SCAN_UNROLL])
                for j in range_constexpr(SCAN_UNROLL):
                    v = Vec(state[j])
                    e0 = ((it * SCAN_UNROLL + j) * P_THREADS + tid) * 4
                    for cc in range_constexpr(4):
                        e = e0 + cc
                        pidv = fx.Int32(v[cc])
                        lp = owner_lp(pidv) if general else pidv - p0
                        hit = (lp >= 0) & (lp < n_own)
                        hit = (hit & (e < total)) if general else hit
                        mask = fx.rocdl.ballot(T.i64, _unwrap(hit))
                        if fx.Int64(mask) != 0:
                            slot = wn + _mbcnt(mask)
                            if hit & (slot < cap_w):
                                (u_item + (w_base + slot)).store((lp << ITEM_BITS) | e)
                                fx.llvm.atomic_add(s_cnt + lp, fx.Int32(1), syncscope=wg_scope)
                        wn = wn + _popc(mask)
                res = yield pre + [wn]
            w_items = fx.Int32(res[SCAN_UNROLL])
            if lane == 0:
                (s_wcnt + wave).store(w_items)
                if w_items > cap_w:
                    (s_tot + 0).store(fx.Int32(1))

        if fx.const_expr(bucketed):
            # ---- gather this workgroup's segments of every bucketed slice into the per-wave lists ----
            it_rs = _rsrc(ITEMS, N_SLICES * sl * 4)
            seg_rs = _rsrc(SEG, groups * N_SLICES * 8)
            if tid < 64:
                ss = seg_ss
                cs = seg_cs
                own = cs[0] + cs[1] + cs[2] + cs[3]
                incl = own
                for d in (1, 2, 4, 8, 16, 32):
                    t = fx.Int32(fx.gpu.shuffle_up(incl, d, 64))
                    incl = incl + (lane >= d).select(t, fx.Int32(0))
                run_off = incl - own
                for j in range_constexpr(4):
                    (s_off + (lane * 4 + j)).store(run_off)
                    (s_pages + (lane * 4 + j)).store((lane * 4 + j) * sl + ss[j] - run_off)
                    run_off = run_off + cs[j]
                if lane == 63:
                    (s_tot + 3).store(incl)
            fx.gpu.barrier()
            n_all = _rfl((s_tot + 3).load())
            n_got = (n_all < cap).select(n_all, fx.Int32(cap))
            for rd in range_constexpr(-(-cap // P_THREADS)):
                u = rd * P_THREADS + tid
                if u < n_got:
                    sidx = fx.Int32(0)
                    for step in (128, 64, 32, 16, 8, 4, 2, 1):
                        cnd = sidx + step
                        sidx = ((s_off + cnd).load() <= u).select(cnd, sidx)
                    x = fx.Int32(_load(it_rs, ((s_pages + sidx).load() + u) * 4, 1))
                    (u_item + u).store(x)
                    fx.llvm.atomic_add(s_cnt + x.shrui(fx.Int32(ITEM_BITS)), fx.Int32(1), syncscope=wg_scope)
            if lane == 0:
                wc = n_all - wave * cap_w
                wc = (wc > 0).select(wc, fx.Int32(0))
                (s_wcnt + wave).store((wc < cap_w).select(wc, fx.Int32(cap_w)))
            if tid == 0:
                if n_all > cap:
                    (s_tot + 0).store(fx.Int32(1))
        else:
            if wg == 0:
                scan(True)
            if wg != 0:
                scan(False)
        fx.gpu.barrier()

        # ---- exclusive prefix of the per-page counts and the list of touched pages (wave 0) ----
        if tid < 64:
            cs = []
            for j in range_constexpr(4):
                cs.append((s_cnt + (lane * 4 + j)).load())
            own = cs[0] + cs[1] + cs[2] + cs[3]
            ts = []
            for j in range_constexpr(4):
                ts.append((cs[j] > 0).select(fx.Int32(1), fx.Int32(0)))
            town = ts[0] + ts[1] + ts[2] + ts[3]
            incl = own
            tincl = town
            for d in (1, 2, 4, 8, 16, 32):
                t = fx.Int32(fx.gpu.shuffle_up(incl, d, 64))
                incl = incl + (lane >= d).select(t, fx.Int32(0))
                tt = fx.Int32(fx.gpu.shuffle_up(tincl, d, 64))
                tincl = tincl + (lane >= d).select(tt, fx.Int32(0))
            run_off = incl - own
            t_off = tincl - town
            for j in range_constexpr(4):
                (s_off + (lane * 4 + j)).store(run_off)
                (s_fill + (lane * 4 + j)).store(run_off)
                if fx.const_expr(hybrid):
                    (s_back + (lane * 4 + j)).store(run_off + cs[j])
                run_off = run_off + cs[j]
                if cs[j] > 0:
                    (s_pages + t_off).store(lane * 4 + j)
                    (s_tidx + (lane * 4 + j)).store(t_off)
                t_off = t_off + ts[j]
            if lane == 63:
                (s_tot + 1).store(tincl)
                (s_tot + 2).store(incl)
        fx.gpu.barrier()

        def fetch_keys(pid):
            base = pid * PAGE_BYTES + g * 512 + l16 * 16
            vs = []
            for t in range_constexpr(N_TILES):
                vs.append(_load(kv_rs, base + t * TILE_BYTES, 4, cpol=KEY_CPOL))
                vs.append(_load(kv_rs, base + t * TILE_BYTES + 256, 4, cpol=KEY_CPOL))
            vs.append(_load(kv_rs, pid * PAGE_BYTES + KEY_BYTES + lane * 4, 1, T.f32, cpol=KEY_CPOL))
            return vs

        # Each wave takes an equal share of the sorted references, weighing a page load as PAGE_WEIGHT references:
        # touched page t (in page order) spans [S_t, S_t + PAGE_WEIGHT + cnt_t) with S_t = off_t + PAGE_WEIGHT*t,
        # its load first, then its references.  A page cut by a share boundary is loaded by both waves.
        n_items = _rfl((s_tot + 2).load())
        n_t = _rfl((s_tot + 1).load())
        w_tot = n_items + PAGE_WEIGHT * n_t
        lane_s = []
        for j in range_constexpr(4):
            t = lane * 4 + j
            t_ok = t < n_t
            pg = (s_pages + t_ok.select(t, fx.Int32(0))).load() & 255
            lane_s.append((t_ok, (s_off + pg).load() + PAGE_WEIGHT * t))

        def boundary(tw):
            # References before weight tw: those of the last page starting at or before it, past its load.
            c = fx.Int32(0)
            for t_ok, sv in lane_s:
                c = c + _popc(fx.rocdl.ballot(T.i64, _unwrap(t_ok & (sv <= tw))))
            ts = (c > 0).select(c - 1, fx.Int32(0))
            pg = _rfl((s_pages + ts).load()) & 255
            off = _rfl((s_off + pg).load())
            cnt_ = _rfl((s_cnt + pg).load())
            d = tw - off - PAGE_WEIGHT * ts - PAGE_WEIGHT
            d = (d > 0).select(d, fx.Int32(0))
            d = (d < cnt_).select(d, cnt_)
            return (n_t > 0).select(off + d, fx.Int32(0)), pg

        ilo, pg_lo = boundary((wave * w_tot) // P_WAVES)
        ihi, _pg_hi = boundary(((wave + 1) * w_tot) // P_WAVES)
        # The share's first page is known now: its keys load while the lists are scattered.
        keys0 = fetch_keys((ihi > ilo).select(pg_lo + p0, fx.Int32(n_pages + 4096)))

        # ---- scatter the per-wave lists into page order ----
        for rd in range_constexpr(-(-(P_WAVES * cap_w) // P_THREADS)):
            u = rd * P_THREADS + tid
            u_ok = u < P_WAVES * cap_w
            wv = u // cap_w
            wv = u_ok.select(wv, fx.Int32(0))
            n_w = (s_wcnt + wv).load()
            n_w = u_ok.select(n_w, fx.Int32(0))
            if (u - wv * cap_w) < n_w:
                x = (u_item + u).load()
                lp = x.shrui(fx.Int32(ITEM_BITS))
                if fx.const_expr(hybrid):
                    rx = (x & ITEM_MASK) // max_blocks
                    if rx < n_lq:
                        dst = fx.llvm.atomic_add(s_fill + lp, fx.Int32(1), syncscope=wg_scope)
                        (o_item + dst).store(x)
                    if rx >= n_lq:
                        dst = fx.llvm.atomic_add(s_back + lp, fx.Int32(-1), syncscope=wg_scope) - 1
                        (o_item + dst).store(x)
                else:
                    dst = fx.llvm.atomic_add(s_fill + lp, fx.Int32(1), syncscope=wg_scope)
                    (o_item + dst).store(x)
        fx.gpu.barrier()
        if fx.const_expr(late_q or hybrid):
            for cq, v in staged:
                if cq < q_chunks_st:
                    _lds_store(s_q + cq * 4, v)
            fx.gpu.barrier()
        overflow = _rfl(s_tot.load())
        zero = fx.Float32(0.0)
        ninf = fx.Float32(float("-inf"))


        def fetch_query(item, from_lds=any_q):
            item = item & ITEM_MASK
            r = item // max_blocks
            pos = item - r * max_blocks
            vs = []
            if fx.const_expr(from_lds):
                rl = r
                if fx.const_expr(hybrid):
                    rl = (r < n_lq - 1).select(r, fx.Int32(n_lq - 1))
                for mh in range_constexpr(2 * M_TILES):
                    vs.append(_lds_load(s_q + (rl * 1024 + mh * 256 + lane * 4), 4, T.i32))
            else:
                q_base = r * (N_HEADS * HEAD_DIM) + l16 * HEAD_DIM + g * 32
                for mi in range_constexpr(M_TILES):
                    qb = q_base + mi * 16 * HEAD_DIM
                    vs.append(_load(q_rs, qb, 4))
                    vs.append(_load(q_rs, qb + 16, 4))
            for mi in range_constexpr(M_TILES):
                vs.append(_lds_load(s_w + (r * N_HEADS + mi * 16 + g * 4), 4, T.f32))
            vs.append((s_ctx + r).load())
            vs.append(r)
            vs.append(pos)
            return vs

        def fetch(item, pid):
            return fetch_keys(pid) + fetch_query(item)

        def compute_val(cur, mid=None):
            scale = cur[2 * N_TILES]
            qo = 2 * N_TILES + 1
            a_packs = [_cat(cur[qo], cur[qo + 1]), _cat(cur[qo + 2], cur[qo + 3])]
            w_frags = [Vec(cur[qo + 4]), Vec(cur[qo + 5])]
            ctx = fx.Int32(cur[qo + 6])
            r = fx.Int32(cur[qo + 7])
            pos = fx.Int32(cur[qo + 8])
            scs = []
            for t in range_constexpr(N_TILES):
                b_pack = _cat(cur[2 * t], cur[2 * t + 1])
                for mi in range_constexpr(M_TILES):
                    scs.append(_mfma(a_packs[mi], b_pack))
            mid_out = None
            if fx.const_expr(mid is not None):
                fx.rocdl.sched_barrier(0)
                mid_out = mid()
            sums = []
            for t in range_constexpr(N_TILES):
                total_ = zero
                for mi in range_constexpr(M_TILES):
                    sc = scs[t * M_TILES + mi]
                    for ii in range_constexpr(4):
                        total_ = total_ + fx.Float32(sc[ii]).maximumf(zero) * fx.Float32(w_frags[mi][ii])
                sums.append(total_)
            val = _reduce_tiles(sums)
            val = val * fx.Float32(scale)
            col = pos * PAGE + lane
            val = (col < ctx).select(val, ninf)
            if fx.const_expr(mid is not None):
                return val, r * (max_seq_len * 4) + col * 4, mid_out
            return val, r * (max_seq_len * 4) + col * 4

        def compute(cur):
            val, off = compute_val(cur)
            _store_f32(out_rs, off, val, cpol=OUT_CPOL)

        # ---- each wave streams its share of the touched pages: keys once, then every reference ----
        last_item = cap - 1
        i_first = (ilo < last_item).select(ilo, fx.Int32(last_item))
        i_last = (ihi - 1 > i_first).select(ihi - 1, i_first)
        i_last = (i_last < last_item).select(i_last, fx.Int32(last_item))
        lp_first = _rfl((o_item + i_first).load()).shrui(fx.Int32(ITEM_BITS)) & 255
        lp_last = _rfl((o_item + i_last).load()).shrui(fx.Int32(ITEM_BITS)) & 255
        tlo = _rfl((s_tidx + lp_first).load())
        thi = (ihi > ilo).select(_rfl((s_tidx + lp_last).load()) + 1, tlo)
        tlast = (thi - 1 > tlo).select(thi - 1, tlo)
        nk = 2 * N_TILES + 1
        nq = 2 * M_TILES + M_TILES + 3

        # The last page's prefetch points past the pool: its loads return zeros and read no memory.
        def next_pid(k, kn):
            return (k + 1 < thi).select(_rfl((s_pages + kn).load()) + p0, fx.Int32(n_pages + 4096))

        def query_at(i, from_lds=any_q):
            ii = (i < i_last).select(i, i_last)
            return fetch_query(_rfl((o_item + ii).load()), from_lds)

        if fx.const_expr(hybrid):
            # A page's bounds and first global-query reference are read a page ahead, so that reference's query
            # is issued before the next page's keys and waiting on it does not drain the key prefetch.
            def page_info(kk):
                lp = _rfl((s_pages + kk).load())
                a = _rfl((s_off + lp).load())
                b = a + _rfl((s_cnt + lp).load())
                m = _rfl((s_fill + lp).load())
                a = (a > ilo).select(a, ilo)
                b = (b < ihi).select(b, ihi)
                m = (m > a).select(m, a)
                m = (m < b).select(m, b)
                gi = _rfl((o_item + (m < last_item).select(m, fx.Int32(last_item))).load())
                return [a, b, m, gi]

            def global_q(info):
                gi = info[3] & ITEM_MASK
                gr = gi // max_blocks
                gr = (info[2] < info[1]).select(gr, fx.Int32(batch))
                gq_base = gr * (N_HEADS * HEAD_DIM) + l16 * HEAD_DIM + g * 32
                gq = []
                for mi in range_constexpr(M_TILES):
                    gq.append(_load(q_rs, gq_base + mi * 16 * HEAD_DIM, 4))
                    gq.append(_load(q_rs, gq_base + mi * 16 * HEAD_DIM + 16, 4))
                return gq

            info0 = page_info(tlo)
            for k, state in range(tlo, thi, fx.Int32(1), init=keys0 + info0 + global_q(info0)):
                k = fx.Int32(k)
                a = fx.Int32(state[nk])
                b = fx.Int32(state[nk + 1])
                m = fx.Int32(state[nk + 2])
                gi = fx.Int32(state[nk + 3]) & ITEM_MASK
                kn = (k + 1 < tlast).select(k + 1, tlast)
                pre_keys = fetch_keys(next_pid(k, kn))
                info_n = page_info(kn)
                gq_n = global_q(info_n)
                keys = [_fence(x) for x in state[:nk]]
                if m < b:
                    gq = [_fence(x) for x in state[nk + 4 : nk + 4 + 2 * M_TILES]]
                    gr = gi // max_blocks
                    gpos = gi - gr * max_blocks
                    gw = [_lds_load(s_w + (gr * N_HEADS + mi * 16 + g * 4), 4, T.f32) for mi in range_constexpr(M_TILES)]
                    compute(keys + gq + gw + [(s_ctx + gr).load(), gr, gpos])
                for i, qs in range(a, m, fx.Int32(1), init=query_at(a, True)):
                    i = fx.Int32(i)
                    qs = list(qs)
                    val, off, pre_q = compute_val(keys + qs[:nq], lambda: query_at(i + 1, True))
                    _store_f32(out_rs, off, val, cpol=OUT_CPOL)
                    yield pre_q
                for i, _s in range(m + 1, b, fx.Int32(1), init=[fx.Int32(0)]):
                    i = fx.Int32(i)
                    compute(keys + query_at(i, False))
                    yield [fx.Int32(0)]
                yield pre_keys + info_n + gq_n
        if fx.const_expr(not hybrid):
            # A reference's logit is stored one reference late, and the last one of a page only after the next
            # page's keys are issued, so the wait on this page's keys can leave that store in flight.  The initial
            # pending store is at out_bytes, past the output buffer's num_records, and is dropped.
            oob = fx.Int32(out_bytes)

            def page(k, keys_in, carry):
                # carry: the next reference's query, then the pending (logit, byte offset).
                kn = (k + 1 < tlast).select(k + 1, tlast)
                pre_keys = fetch_keys(next_pid(k, kn))
                fx.rocdl.sched_barrier(0)
                _store_f32(out_rs, fx.Int32(carry[nq + 1]), carry[nq], cpol=OUT_CPOL)
                fx.rocdl.sched_barrier(0)
                keys = [_fence(x) for x in keys_in]
                kc = (k < tlast).select(k, tlast)
                lp = _rfl((s_pages + kc).load())
                a = _rfl((s_off + lp).load())
                b = a + _rfl((s_cnt + lp).load())
                a = (a > ilo).select(a, ilo)
                b = (b < ihi).select(b, ihi)
                b = (k < thi).select(b, a)
                for i, qs in range(a, b, fx.Int32(1), init=list(carry[:nq]) + [zero, oob]):
                    i = fx.Int32(i)
                    qs = list(qs)
                    val, off = compute_val(keys + qs[:nq])
                    pre_q = query_at(i + 1)
                    _store_f32(out_rs, fx.Int32(qs[nq + 1]), qs[nq], cpol=OUT_CPOL)
                    q_after = yield pre_q + [val, off]
                return pre_keys, list(q_after)

            # Two pages per iteration, so the two key register sets alternate and no copy waits on a key load
            # before the next prefetch is issued; an odd share's last half page has no references.
            n_pairs = (thi - tlo + 1) // 2
            init = keys0 + query_at(i_first) + [zero, oob]
            for kk, state in range(fx.Int32(0), n_pairs, fx.Int32(1), init=init):
                k0 = tlo + fx.Int32(kk) * 2
                keys1, carry = page(k0, list(state[:nk]), list(state[nk:]))
                keys2, carry = page(k0 + 1, keys1, carry)
                res = yield keys2 + carry
            _store_f32(out_rs, fx.Int32(res[nk + nq + 1]), res[nk + nq], cpol=OUT_CPOL)

        # ---- list overflow (degenerate tables): every owned entry, one at a time ----
        if overflow != 0:
            for e, _s in range(wave, fx.Int32(total), fx.Int32(P_WAVES), init=[fx.Int32(0)]):
                e = fx.Int32(e)
                lp = owner_lp(_sload(bt_rs, e * 4))
                if (lp >= 0) & (lp < n_own):
                    compute(fetch(e, lp + p0))
                yield [fx.Int32(0)]

    @flyc.jit
    def launch(Q, KV, W, CTX, BT, OUT, ITEMS, SEG, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        kernel(Q, KV, W, CTX, BT, OUT, ITEMS, SEG).launch(
            grid=(groups, 1, 1), block=(P_THREADS, 1, 1), stream=stream
        )

    launch.compile_hints = dict(COMPILE_HINTS, waves_per_eu=P_THREADS // 256)
    return launch




def run(*, q, kv_cache, weights, context_lens, block_tables, logits, page_size, preshuffled):
    batch, max_blocks = block_tables.shape
    paged = batch >= PAGE_MAJOR_MIN_BATCH and batch * max_blocks <= ITEM_MASK
    args = (
        q.view(torch.uint8).reshape(-1),
        kv_cache.reshape(-1),
        weights.reshape(-1),
        context_lens.reshape(-1),
        block_tables.reshape(-1),
        logits.reshape(-1),
    )
    stream = torch.cuda.current_stream()
    if paged:
        n_pages = kv_cache.shape[0]
        p_threads = P_THREADS_LDS_Q if batch <= LDS_Q_MAX_BATCH else P_THREADS
        bucketed = batch >= BUCKET_MIN_BATCH and _paged_geometry(n_pages)[0] <= N_SLICES
        launch = _compile_paged(batch, n_pages, max_blocks, logits.shape[1], p_threads, bucketed)
        if bucketed:
            bucket, sl, groups = _compile_bucket(batch, n_pages, max_blocks)
            items = torch.empty(N_SLICES * sl, dtype=torch.int32, device=q.device)
            seg = torch.empty(groups * N_SLICES * 2, dtype=torch.int32, device=q.device)
            bucket(args[4], items, seg, stream)
            launch(*args, items, seg, stream)
        else:
            launch(*args, args[4], args[4], stream)
    else:
        launch = _compile(batch, n_pages=kv_cache.shape[0], max_blocks=max_blocks, max_seq_len=logits.shape[1])
        launch(*args, stream)
