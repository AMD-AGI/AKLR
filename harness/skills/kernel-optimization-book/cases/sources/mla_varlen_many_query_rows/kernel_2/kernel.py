"""MLA prefill attention that also returns each query's log-sum-exp (sglang's chunked-prefix passes: the causal pass
over the extend tokens, and the pass over a prefix chunk that every query reads whole; causal over a prefix too), in
fp8: q, k and v are rounded to float8_e4m3fn (one FlyDSL launch for all three) and aiter's persistent ASM prefill
runs at the native 12 heads, causal or not, on a persistent work plan built here once per shape (``ps_plan.py``; a
single sequence's offsets are fixed by the row counts), so that every query tile, split or not, leaves fp32 partials
with their log-sum-exp, and each 3-head cluster sits on two XCDs. A causal call with as many queries as keys takes a
cost-model plan: at the query counts in FILL_PLAN_N a capacity plan (each tile longer than the smallest CU capacity
that packs is cut once into a piece of that capacity and the rest, and the pieces are packed best fit, longest first),
otherwise each tile's keys cut evenly into pieces, placed longest first on the least-loaded CU, the piece length
chosen to minimise the predicted makespan; any other piece takes the plan aiter's planner builds with
need_lse, its CU lists permuted. No ASM call reads more than 65536 keys: a longer key range is cut
into segments, each its own call (causal: the prefix before the queries' own keys in segments read whole, then each
65536-query block reads its own keys' segments before it whole and its own causally). A FlyDSL kernel merges each
query tile's partials, from every segment, in a fixed order into the output and writes the tile's natural-log lse.
One sequence: dispatch serves only the sequence count the workloads measure."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from .host_plan import reduce_depth, reduce_variants, upload

N_HEADS = 12
QK_DIM = 192
V_DIM = 128
TILE_Q = 256  # the plan's query tile
N_CU = 256

# --- FlyDSL map reduce. Each query tile s has a descriptor row [out_base, n_rows, n_splits, p_0 .. p_{MS-1}] with
# out_base = q_start * H, n_rows = (q_end - q_start) * H and p_j = partial row j * H (padded with p_0). Row x of the
# tile (x = local_q * H + h) merges partial rows p_j + x by their natural-log lse, in j order, into out_base + x, and
# writes the merged lse, max + ln(sum of exp(lse_j - max)), to lse row out_base + x.
_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)
VEC = 4  # fp32 values per lane: one 16-byte load
LANES_PER_ROW = V_DIM // VEC
NUM_THREADS = 256
ROWS_PER_BLOCK = NUM_THREADS // LANES_PER_ROW
DESC_HEAD = 3
# row groups of ROWS_PER_BLOCK rows each workgroup merges, all their loads issued before any merge (divides
# TILE_Q * N_HEADS // ROWS_PER_BLOCK): 2 takes the reduce 0.5 us under 1 at 3072 queries and 2.5 us at 15360
REDUCE_ROW_GROUPS = 2
# deepest split that merges REDUCE_ROW_GROUPS groups a workgroup: each group's partials are held at once, so the
# scratch of a deep merge doubles (depth 448 failed to launch with 8 GiB free); deeper splits merge one group a
# workgroup, each row's result the same
REDUCE_ROW_GROUPS_MAX_SPLITS = 16


def _row_groups(max_splits: int) -> int:
    return REDUCE_ROW_GROUPS if max_splits <= REDUCE_ROW_GROUPS_MAX_SPLITS else 1


def _view(ptr, dtype, shape, stride):
    return fx.rocdl.make_buffer_tensor(fx.make_view(fx.recast_iter(dtype, ptr), fx.make_layout(shape, stride)))


@functools.cache
def compile_reduce(max_splits: int, short_splits: int = 0, row_groups: int = 1):
    """Tiles with at most short_splits splits take an unroll of that depth, the others one of max_splits."""
    MS = max_splits
    ROW_GROUPS = row_groups
    STRIDE = DESC_HEAD + MS

    @flyc.kernel(known_block_size=[NUM_THREADS, 1, 1])
    def reduce_kernel(
        part: fx.Pointer,  # f32 [P, V_DIM] (P = partial rows * H)
        lse: fx.Pointer,  # f32 [P]
        desc: fx.Pointer,  # i32 [n_tiles, STRIDE]
        out: fx.Pointer,  # bf16 [R, V_DIM]
        out_lse: fx.Pointer,  # f32 [R]
        n_part: fx.Int32,
        n_out: fx.Int32,
        n_tiles: fx.Int32,
    ):
        tid = fx.thread_idx.x
        bx = fx.block_idx.x
        by = fx.block_idx.y
        c_lanes = fx.Int32(LANES_PER_ROW)
        x = bx * fx.Int32(ROWS_PER_BLOCK * ROW_GROUPS) + tid // c_lanes
        lane = tid % c_lanes

        g_desc = _view(desc, fx.Int32, (n_tiles * fx.Int32(STRIDE),), (1,))
        g_part = _view(part, fx.Float32, (n_part, V_DIM), (V_DIM, 1))
        g_lse = _view(lse, fx.Float32, (n_part,), (1,))
        g_out = _view(out, fx.BFloat16, (n_out, V_DIM), (V_DIM, 1))
        r_lse = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(out_lse, n_out * fx.Int32(4)))

        base = by * fx.Int32(STRIDE)
        out_base = g_desc[base]
        n_rows = g_desc[base + fx.Int32(1)]
        n_splits = g_desc[base + fx.Int32(2)]
        last = n_rows - fx.Int32(1)

        reg_layout = fx.make_layout(VEC, 1)
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        neg_inf = fx.Float32(float("-inf"))

        def body(ms):
            # every row group's loads first, then each one's merge and store
            p_rows = [g_desc[base + fx.Int32(DESC_HEAD + j)] for j in range(ms)]
            loaded = []
            for u in fx.range_constexpr(ROW_GROUPS):
                xu = x + fx.Int32(u * ROWS_PER_BLOCK)
                # a row past the tile reads the tile's last (in bounds) and stores nothing
                act = xu <= last
                xu = (xu > last).select(last, xu)
                lses = []
                parts = []
                for j in fx.range_constexpr(ms):
                    prow = p_rows[j] + xu
                    l = g_lse[prow]
                    if j >= 1:  # an unsplit tile pads its one partial: weigh the copies 0
                        l = (fx.Int32(j) < n_splits).select(l, neg_inf)
                    lses.append(l)
                    tiled = fx.logical_divide(fx.slice(g_part, (prow, None)), reg_layout)
                    frag = fx.make_rmem_tensor(reg_layout, fx.Float32)
                    fx.copy_atom_call(atom, fx.slice(tiled, (None, lane)), frag)
                    parts.append(frag.load())
                loaded.append((xu, act, lses, parts))

            for xu, act, lses, parts in loaded:
                m = lses[0]
                for j in fx.range_constexpr(1, ms):
                    m = m.maximumf(lses[j])
                zero = fx.Float32(0.0)
                finite = m > neg_inf
                m = finite.select(m, zero)

                acc = [zero for _ in fx.range_constexpr(VEC)]
                den = zero
                for j in fx.range_constexpr(ms):
                    w = fx.Float32(fx.rocdl.exp2(T.f32, ((lses[j] - m) * _LOG2E).ir_value()))
                    den = den + w
                    v = parts[j]
                    acc = [acc[i] + w * v[i] for i in fx.range_constexpr(VEC)]
                inv = fx.Float32((den > zero).select(fx.rocdl.rcp(T.f32, den.ir_value()), zero))

                res = fx.make_rmem_tensor(reg_layout, fx.BFloat16)
                res.store(fx.Vector.from_elements([(acc[i] * inv).to(fx.BFloat16) for i in fx.range_constexpr(VEC)],
                                                  dtype=fx.BFloat16))
                out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
                out_tiled = fx.logical_divide(fx.slice(g_out, (out_base + xu, None)), reg_layout)
                # log2(0) = -inf leaves a row that read no key at -inf
                row_lse = m + fx.Float32(fx.rocdl.log(T.f32, den.ir_value())) * _LN2
                if act:
                    fx.copy_atom_call(out_atom, res, fx.slice(out_tiled, (None, lane)))
                    # the row's first lane stores its lse
                    if lane == fx.Int32(0):
                        rocdl.raw_ptr_buffer_store(
                            row_lse.ir_value(), r_lse, ((out_base + xu) * fx.Int32(4)).ir_value(),
                            fx.Int32(0).ir_value(),
                        )

        if 0 < short_splits < MS:
            if n_splits <= fx.Int32(short_splits):
                body(short_splits)
            else:
                body(MS)
        else:
            body(MS)

    @flyc.jit
    def launch(
        part: fx.Pointer,
        lse: fx.Pointer,
        desc: fx.Pointer,
        out: fx.Pointer,
        out_lse: fx.Pointer,
        n_part: fx.Int32,
        n_out: fx.Int32,
        n_tiles: fx.Int32,
        n_blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        reduce_kernel(part, lse, desc, out, out_lse, n_part, n_out, n_tiles).launch(
            grid=(n_blocks, n_tiles, 1), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return launch

# --- FlyDSL fused bf16 -> fp8 e4m3fn cast of q, k and v in one launch. Each tensor is a flat run of 8-element rows;
# block b owns unroll x 256 consecutive rows of one tensor (the blocks of q come first, then k, then v), each
# lane one 16-byte nontemporal bf16 load and one 8-byte fp8 store per step. The buffers' sizes bound the tails.
CAST_THREADS = 256
CAST_VEC = 8
# Rows per lane, and the loads' cache policy: the bf16 inputs are read once, so they load nontemporal (slc) and leave
# the caches to the fp8 outputs the ASM reads next; the stores keep the default policy (nontemporal stores make the
# cast alone 19 % faster on 893/35107 but the ASM slower by more). Measured on cast + ASM + reduce in CUDA graphs:
# nontemporal loads at unroll 2 against default loads at unroll 1-2: 893/35107 -1.2 %, 2732/35107 -0.6 %,
# 2732/104093 -1.8 %, 9397/104093 -0.5 %, 16384/65536 -0.5 %, 16384/131072 -0.4 %; unroll 2 beats 1, 3 and 4 there.
CAST_UNROLL = 2
CAST_LOAD_POLICY = 2  # slc: nontemporal


def _flat_view(ptr, dtype, n_rows, width):
    t = fx.make_view(fx.recast_iter(dtype, ptr), fx.make_layout((n_rows, width), (width, 1)))
    return fx.rocdl.make_buffer_tensor(t, max_size=False)


@functools.cache
def compile_cast(unroll: int):
    rows_per_block = CAST_THREADS * unroll
    @flyc.kernel(known_block_size=[CAST_THREADS, 1, 1])
    def cast_kernel(
        q: fx.Pointer, k: fx.Pointer, v: fx.Pointer,  # bf16
        qo: fx.Pointer, ko: fx.Pointer, vo: fx.Pointer,  # fp8 bytes, as i32 pairs
        nq: fx.Int32, nk: fx.Int32, nv: fx.Int32,  # 8-element rows
        bq: fx.Int32, bk: fx.Int32,  # blocks of q, of q and k
    ):  # fmt: skip
        tid = fx.thread_idx.x
        bx = fx.block_idx.x
        reg_in = fx.make_layout(CAST_VEC, 1)
        reg_out = fx.make_layout(2, 1)
        atom_in = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CAST_LOAD_POLICY), fx.BFloat16)
        atom_out = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)

        def body(src, dst, n, b):
            g_in = _flat_view(src, fx.BFloat16, n, CAST_VEC)
            g_out = _flat_view(dst, fx.Int32, n, 2)
            row0 = b * fx.Int32(rows_per_block) + tid
            vals = []
            for u in fx.range_constexpr(unroll):
                row = row0 + fx.Int32(u * CAST_THREADS)
                frag = fx.make_rmem_tensor(reg_in, fx.BFloat16)
                fx.copy_atom_call(atom_in, fx.slice(g_in, (row, None)), frag)
                vals.append(frag.load())
            for u in fx.range_constexpr(unroll):
                row = row0 + fx.Int32(u * CAST_THREADS)
                x = vals[u]
                f = [x[i].to(fx.Float32) for i in fx.range_constexpr(CAST_VEC)]
                words = []
                for w in fx.range_constexpr(2):
                    lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, f[4 * w].ir_value(), f[4 * w + 1].ir_value(),
                                                  fx.Int32(0).ir_value(), False)
                    hi = fx.rocdl.cvt_pk_fp8_f32(T.i32, f[4 * w + 2].ir_value(), f[4 * w + 3].ir_value(),
                                                  lo, True)
                    words.append(fx.Int32(hi))
                res = fx.make_rmem_tensor(reg_out, fx.Int32)
                res.store(fx.Vector.from_elements(words, dtype=fx.Int32))
                fx.copy_atom_call(atom_out, res, fx.slice(g_out, (row, None)))

        if bx < bq:
            body(q, qo, nq, bx)
        elif bx < bk:
            body(k, ko, nk, bx - bq)
        else:
            body(v, vo, nv, bx - bk)

    @flyc.jit
    def launch(
        q: fx.Pointer, k: fx.Pointer, v: fx.Pointer,
        qo: fx.Pointer, ko: fx.Pointer, vo: fx.Pointer,
        nq: fx.Int32, nk: fx.Int32, nv: fx.Int32,
        bq: fx.Int32, bk: fx.Int32, n_blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):  # fmt: skip
        assert unroll >= 1  # the unroll is a closure int the launcher reads, so it is part of the cache key
        cast_kernel(q, k, v, qo, ko, vo, nq, nk, nv, bq, bk).launch(
            grid=(n_blocks, 1, 1), block=(CAST_THREADS, 1, 1), stream=stream
        )

    return launch


# CAST_VEC-wide rows one launch converts of each tensor: their byte offsets stay within int32 (2**26 rows are 1 GiB
# of bf16)
CAST_MAX_ROWS = 1 << 26


def cast_fp8(q, k, v, qf, kf, vf, unroll: int):
    """q, k, v (contiguous bf16) -> qf, kf, vf (contiguous fp8 e4m3fn) in one launch, one per CAST_MAX_ROWS rows of
    the largest past that."""
    counts = [x.numel() // CAST_VEC for x in (q, k, v)]
    rows = CAST_THREADS * unroll
    cb = lambda n: (n + rows - 1) // rows  # noqa: E731
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    for r0 in range(0, max(counts), CAST_MAX_ROWS):
        nq, nk, nv = (min(max(n - r0, 0), CAST_MAX_ROWS) for n in counts)
        bq, bk, bv = cb(nq), cb(nk), cb(nv)
        src = [x.data_ptr() + r0 * CAST_VEC * 2 for x in (q, k, v)]
        dst = [x.data_ptr() + r0 * CAST_VEC for x in (qf, kf, vf)]
        compile_cast(unroll)(
            *(flyc.from_c_void_p(fx.BFloat16, p) for p in src), *(flyc.from_c_void_p(fx.Int32, p) for p in dst),
            nq, nk, nv, bq, bq + bk, bq + bk + bv, stream,
        )  # fmt: skip


def _d1a(work_indptr, work_info):
    """Permute aiter's whole CU lists so each 3-head cluster sits on two XCDs (WG w runs on XCD w % 8)."""
    wi = work_indptr.tolist()
    info = work_info.view(-1, 8).tolist()
    n = len(wi) - 1
    clusters = {}
    for l in range(n):
        cs = {(info[w][7] & 0xFFFF) // 3 for w in range(wi[l], wi[l + 1])}
        if len(cs) != 1:
            return work_indptr, work_info
        clusters.setdefault(cs.pop(), []).append(l)
    if n != N_CU or len(clusters) != 4 or any(len(v) != 64 for v in clusters.values()):
        return work_indptr, work_info
    new = [None] * n
    for c, ls in clusters.items():
        for i, l in enumerate(ls):
            new[(i // 2) * 8 + 2 * c + (i % 2)] = info[wi[l] : wi[l + 1]]
    indptr, flat = [0], []
    for lst in new:
        for it in lst:
            flat += it
        indptr.append(indptr[-1] + len(lst))
    rest = work_info.view(-1)[len(flat):].tolist()
    dev = work_info.device
    return (torch.tensor(indptr, dtype=torch.int32, device=dev),
            torch.tensor(flat + rest, dtype=torch.int32, device=dev).view(work_info.shape))


# Most keys one ASM call reads: longer key ranges are cut into segments of this many, each its own call, and the
# reduce merges every segment's partials by their lse.
KV_SEGMENT = 65536
# query counts (n_q == n_kv, causal) that take fill_plan over lpt_plan, raced on cast + ASM + reduce
FILL_PLAN_N = frozenset((6144, 7680, 15360))
# query counts (n_q == n_kv, causal) that take partition_plan: whole tiles, 3 per CU, no split and no merge depth
PARTITION_PLAN_N = frozenset((16384,))
# query counts (n_q == n_kv, causal) that take pair_chain_plan: short tiles paired, long tiles chained, <= 2 works per CU
PAIR_CHAIN_N = frozenset((8480, 9397))
# plans kept per shape: a forward's layers share one, and serving sees new lengths without end
PLANS_KEPT = 512


@functools.lru_cache(maxsize=PLANS_KEPT)
def _piece_plan(n_q: int, n_kv: int, causal: bool, device):
    """aiter's persistent plan with need_lse for n_q queries over n_kv keys (one sequence), its CU lists permuted,
    the piece's offsets, and per query tile (q_start, q_end, its partial rows in split order).

    The plan is built on the host and copied in stream order (aiter's own planner writes its device buffers with a
    synchronous hipMemcpy on the null stream, which does not order with the current torch stream)."""
    from .ps_plan import fill_plan, lpt_plan, pair_chain_plan, partition_plan, ps_plan

    if causal and n_q == n_kv:
        # the cost-model plans already place each 3-head cluster on its two XCDs
        plan = partition_plan(n_q, n_kv, N_HEADS, num_cus=N_CU, tile_q=TILE_Q) if n_q in PARTITION_PLAN_N else None
        if plan is None and n_q in PAIR_CHAIN_N:
            plan = pair_chain_plan(n_q, n_kv, N_HEADS, num_cus=N_CU, tile_q=TILE_Q)
        if plan is None and n_q in FILL_PLAN_N:
            plan = fill_plan(n_q, n_kv, N_HEADS, num_cus=N_CU, tile_q=TILE_Q)
        if plan is None:
            plan = lpt_plan(n_q, n_kv, N_HEADS, num_cus=N_CU, tile_q=TILE_Q)
        work_indptr, works, tiles, n_partial, _ = plan
        work_indptr = torch.tensor(work_indptr, dtype=torch.int32)
        work_info = torch.tensor(works, dtype=torch.int32)
    else:
        work_indptr, works, indptr, final, partial = ps_plan(
            [0, n_q], [0, n_kv], [n_kv], N_HEADS, num_cus=N_CU, qlen_granularity=TILE_Q, kvlen_granularity=128,
            block_size=1, is_causal=causal,
        )  # fmt: skip
        work_indptr, work_info = _d1a(
            torch.tensor(work_indptr, dtype=torch.int32), torch.tensor(works, dtype=torch.int32)
        )
        tiles = [(*final[t], partial[indptr[t] : indptr[t + 1]]) for t in range(len(final))]
        n_partial = max(r for _, _, rows in tiles for r in rows) + TILE_Q
    # one copy in stream order from pinned memory, without waiting on the device (host_plan.upload)
    work_indptr, work_info, offsets_q, offsets_k = upload(
        [work_indptr.numpy(), work_info.numpy(), np.array([0, n_q]), np.array([0, n_kv])], device
    )
    indices = _indices(device, n_kv)
    return work_indptr, work_info, offsets_q, offsets_k, indices, n_partial, tiles


@functools.lru_cache(maxsize=PLANS_KEPT)
def _plan(n_q: int, n_kv: int, causal: bool, device):
    """The ASM calls over one sequence, none reading more than KV_SEGMENT keys, and the reduce over all of them.
    Without the causal mask every query reads key segments [s, s + KV_SEGMENT); with it, the n_kv - n_q prefix keys
    before the queries' own are read whole in such segments, and query block [j, j + KV_SEGMENT) reads its own keys'
    segments before it whole and its own causally."""
    pieces = []
    if causal:
        prefix = n_kv - n_q
        pieces = [(0, n_q, i, min(i + KV_SEGMENT, prefix), False) for i in range(0, prefix, KV_SEGMENT)]
        for j in range(0, n_q, KV_SEGMENT):
            q_end = min(j + KV_SEGMENT, n_q)
            pieces += [(j, q_end, prefix + i, prefix + i + KV_SEGMENT, False) for i in range(0, j, KV_SEGMENT)]
            pieces.append((j, q_end, prefix + j, prefix + q_end, True))
    else:
        pieces = [(0, n_q, i, min(i + KV_SEGMENT, n_kv), False) for i in range(0, n_kv, KV_SEGMENT)]
    calls, groups, base = [], {}, 0
    for q0, q1, k0, k1, piece_causal in pieces:
        work_indptr, work_info, offsets_q, offsets_k, indices, n_partial, tiles = _piece_plan(
            q1 - q0, k1 - k0, piece_causal, device
        )
        for q_start, q_end, rows in tiles:
            groups.setdefault((q0 + q_start, q0 + q_end), []).extend(base + r for r in rows)
        calls.append((q0, q1, k0, k1, piece_causal, work_indptr, work_info, offsets_q, offsets_k, indices, base,
                      n_partial))  # fmt: skip
        base += n_partial
    spans = sorted(groups)
    # every query row reduced exactly once
    assert spans[0][0] == 0 and spans[-1][1] == n_q and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    counts = [len(groups[span]) for span in spans]
    # the deepest split up to a depth of host_plan.REDUCE_SPLITS (every one built at warm_up), a tile padding its
    # partials with its first at weight 0: the output is bit for bit the exact depth's
    max_splits, short = reduce_depth(max(counts), counts)
    desc = []
    for q_start, q_end in spans:
        ps = [r * N_HEADS for r in groups[(q_start, q_end)]]
        ps += [ps[0]] * (max_splits - len(ps))
        desc += [q_start * N_HEADS, (q_end - q_start) * N_HEADS, len(groups[(q_start, q_end)])] + ps
    (desc_t,) = upload([np.asarray(desc)], device)
    one = _shared(device)[1]
    row_groups = _row_groups(max_splits)
    n_blocks = (TILE_Q * N_HEADS) // (ROWS_PER_BLOCK * row_groups)
    launch = compile_reduce(max_splits, short, row_groups)
    return tuple(calls), one, base, desc_t, len(spans), launch, n_blocks



# keys every piece can index: a piece takes the first n_kv (one ASM call reads at most KV_SEGMENT, or a planned
# shape's whole key range)
_SHARED_KEYS = 1 << 18


@functools.cache
def _shared(device):
    """Per device: 0 .. _SHARED_KEYS - 1, and the 1.0 every ASM call takes as its scales."""
    return torch.arange(_SHARED_KEYS, dtype=torch.int32, device=device), torch.ones((), dtype=torch.float32, device=device)


def _indices(device, n_kv):
    return _shared(device)[0][:n_kv] if n_kv <= _SHARED_KEYS else torch.arange(n_kv, dtype=torch.int32, device=device)


# deepest reduce warm_up builds: a deep merge holds its partials in scratch, and under a vLLM rank's few free GiB
# the deepest launches fail (HSA_STATUS_ERROR_OUT_OF_RESOURCES: depth 768 with 8 GiB free, 384 with 4); a plan
# deeper than this (keys past ~8 segments) builds its reduce when it first runs, as before warm_up
WARM_MAX_DEPTH = 128


def warm_up(device, max_depth=WARM_MAX_DEPTH):
    """Build every reduce a plan can ask for (``host_plan.reduce_variants``), each by one launch over one query row:
    no serving call compiles one. Returns how many it built."""
    variants = reduce_variants() if max_depth is None else reduce_variants(max_depth)
    for depth, short in variants:
        part = torch.zeros((N_HEADS, V_DIM), dtype=torch.float32, device=device)
        lse = torch.zeros((N_HEADS,), dtype=torch.float32, device=device)
        desc = torch.zeros((DESC_HEAD + depth,), dtype=torch.int32, device=device)
        desc[1:3] = torch.tensor([N_HEADS, 1], dtype=torch.int32)
        out = torch.empty((N_HEADS, V_DIM), dtype=torch.bfloat16, device=device)
        out_lse = torch.empty((N_HEADS,), dtype=torch.float32, device=device)
        compile_reduce(depth, short, _row_groups(depth))(
            flyc.from_c_void_p(fx.Float32, part.data_ptr()), flyc.from_c_void_p(fx.Float32, lse.data_ptr()),
            flyc.from_c_void_p(fx.Int32, desc.data_ptr()), flyc.from_c_void_p(fx.BFloat16, out.data_ptr()),
            flyc.from_c_void_p(fx.Float32, out_lse.data_ptr()), N_HEADS, N_HEADS, 1, 1,
            fx.Stream(torch.cuda.current_stream(device)),
        )  # fmt: skip
    torch.cuda.synchronize(device)
    return len(variants)


# --- Fused small-n causal attention (one sequence, n_q == n_kv <= SMALL_N_MAX): one launch, one wave per 16-query
# block and head. q, k and v are rounded to e4m3 and back to bf16 in registers; S^T = K Q^T and O^T = V^T P^T on bf16
# 16x16x16 MFMAs (lane l, r = l % 16, g = l // 16: A[r][4g + v], B[r][4g + v], C[4g + v][r]), so the S^T accumulator
# is P^T's B operand as it stands. Lane group g sums the 8-dim chunks 4j + g (j < 6) of q . k. Online softmax in the exp2
# domain over every key block (blocks past the query's keys are masked); output and lse are written directly.
SMALL_N_MAX = 257
_SB = 16  # queries / keys per block
_SMALL_WAVES = 4  # waves per workgroup, each a stride-4 share of the key blocks, merged through LDS


def _rnd4(f):
    """4 fp32 -> e4m3fn -> 4 bf16 (exact back conversion)."""
    lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, f[0].ir_value(), f[1].ir_value(), fx.Int32(0).ir_value(), False)
    w = fx.rocdl.cvt_pk_fp8_f32(T.i32, f[2].ir_value(), f[3].ir_value(), lo, True)
    one = fx.Float32(1.0).ir_value()
    a = fx.Vector(fx.rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), w, one, False))
    b = fx.Vector(fx.rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), w, one, True))
    return fx.Vector.from_elements([a[0], a[1], b[0], b[1]], dtype=fx.BFloat16).bitcast(fx.Int16)


def _cvt_qk(raw):
    """6 loaded vec8 bf16 chunks -> 12 e4m3-rounded bf16x4 MFMA operands."""
    ops = []
    for x in raw:
        f = [x[i].to(fx.Float32) for i in range(8)]
        ops.append(_rnd4(f[0:4]))
        ops.append(_rnd4(f[4:8]))
    return ops


def _fp8w(f):
    """4 fp32 -> one packed e4m3fn word (the word _rnd4 converts back)."""
    lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, f[0].ir_value(), f[1].ir_value(), fx.Int32(0).ir_value(), False)
    return fx.rocdl.cvt_pk_fp8_f32(T.i32, f[2].ir_value(), f[3].ir_value(), lo, True)


def _cvt_qk8(raw):
    """6 loaded vec8 bf16 chunks -> 6 e4m3 x8 (i64) MFMA operands, converted straight from bf16 pairs."""
    ops = []
    one = fx.Float32(1.0).ir_value()
    for x in raw:
        ws = []
        for hlf in range(2):
            acc = fx.Vector.from_elements([fx.Int16(0), fx.Int16(0)], dtype=fx.Int16).ir_value()
            for sel in range(2):
                pr = fx.Vector.from_elements([x[4 * hlf + 2 * sel], x[4 * hlf + 2 * sel + 1]], dtype=fx.BFloat16)
                acc = fx.rocdl.cvt_scalef32_pk_fp8_bf16(T.vec(2, T.i16), acc, pr.ir_value(), one, bool(sel))
            ws.append(fx.Vector(acc).bitcast(fx.Int32)[0])
        ops.append(fx.Vector.from_elements(ws, dtype=fx.Int32).bitcast(fx.Int64)[0].ir_value())
    return ops


def _attn_step(kb, kops, vraw, qops, qrow, last, g, scale2, m, lsum, o):
    """One 16-key block of online softmax for a 16-query block (traced inside the fused kernel's runtime if)."""
    neg_inf = fx.Float32(float("-inf"))
    zero = fx.Float32(0.0)
    z4 = fx.Vector.from_elements([zero, zero, zero, zero], dtype=fx.Float32)
    vops = [_rnd4([vraw[i][t].to(fx.Float32) for i in range(4)]) for t in range(V_DIM // 16)]
    s = z4
    if len(qops) == 6:  # fp8 QK: 6 16x16x32 e4m3 MFMAs, lane group g holding chunk 4j + g
        kops = _cvt_qk8(kops)
        for c in range(6):
            s = fx.Vector(rocdl.mfma_f32_16x16x32_fp8_fp8(T.vec(4, T.f32), [kops[c], qops[c], s, 0, 0, 0]))
    else:
        kops = _cvt_qk(kops)
        for c in range(12):
            s = fx.Vector(rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [kops[c], qops[c], s, 0, 0, 0]))
    sv = []
    for i in range(4):
        key = kb * fx.Int32(_SB) + g * fx.Int32(4) + fx.Int32(i)
        ok = (key <= qrow) & (key <= last)
        sv.append(ok.select(fx.Float32(s[i]) * scale2, neg_inf))
    mb = sv[0].maximumf(sv[1]).maximumf(sv[2]).maximumf(sv[3])
    mb = mb.maximumf(mb.shuffle_xor(fx.Int32(16), fx.Int32(64)))
    mb = mb.maximumf(mb.shuffle_xor(fx.Int32(32), fx.Int32(64)))
    m_new = m.maximumf(mb)
    m_use = (m_new > neg_inf).select(m_new, zero)
    alpha = fx.Float32(fx.rocdl.exp2(T.f32, (m - m_use).ir_value()))
    p = [fx.Float32(fx.rocdl.exp2(T.f32, (sv[i] - m_use).ir_value())) for i in range(4)]
    lsum = lsum * alpha + (p[0] + p[1]) + (p[2] + p[3])
    pb = fx.Vector.from_elements([p[i].to(fx.BFloat16) for i in range(4)], dtype=fx.BFloat16).bitcast(fx.Int16)
    o = list(o)
    for t in range(V_DIM // 16):
        ot = o[t]
        sc = fx.Vector.from_elements([fx.Float32(ot[i]) * alpha for i in range(4)], dtype=fx.Float32)
        o[t] = fx.Vector(rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [vops[t], pb, sc, 0, 0, 0]))
    return (m_new, lsum, *o)


@functools.cache
def compile_small_attn(nblk: int, nw: int = _SMALL_WAVES, depth: int = 1, qk_fp8: bool = False):
    H = N_HEADS
    NW = nw
    NIT = (nblk + NW - 1) // NW
    NT = V_DIM // 16

    @fx.struct
    class SmallStorage:
        o: fx.Array[fx.Float32, NW * 64 * NT * 4, 16]
        ml: fx.Array[fx.Float32, NW * 64 * 4, 16]

    @flyc.kernel(known_block_size=[64 * NW, 1, 1])
    def small_attn_kernel(
        q: fx.Pointer, k: fx.Pointer, v: fx.Pointer,  # bf16
        out: fx.Pointer, lse: fx.Pointer,  # bf16, f32
        n: fx.Int32, scale2: fx.Float32,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        l = tid % fx.Int32(64)
        w = tid // fx.Int32(64)
        bi = fx.block_idx.x
        r = l % fx.Int32(16)
        g = l // fx.Int32(16)
        h = bi % fx.Int32(H)
        qblk = fx.Int32(nblk - 1) - bi // fx.Int32(H)
        nrows = n * fx.Int32(H)
        last = n - fx.Int32(1)
        g_q = _view(q, fx.BFloat16, (nrows, QK_DIM), (QK_DIM, 1))
        g_k = _view(k, fx.BFloat16, (nrows, QK_DIM), (QK_DIM, 1))
        g_v2 = _view(v, fx.BFloat16, (nrows, V_DIM), (V_DIM, 1))
        g_o = _view(out, fx.BFloat16, (nrows, V_DIM), (V_DIM, 1))
        r_lse = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(lse, nrows * fx.Int32(4)))
        lay8 = fx.make_layout(8, 1)
        lay4 = fx.make_layout(4, 1)
        atom8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        atom_o = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)

        def load_qk_raw(gt, row):
            # chunk j * 4 + g: the four lane groups read 64 contiguous bytes of a row per load
            raw = []
            tiled = fx.logical_divide(fx.slice(gt, (row * fx.Int32(H) + h, None)), lay8)
            for j in fx.range_constexpr(6):
                frag = fx.make_rmem_tensor(lay8, fx.BFloat16)
                fx.copy_atom_call(atom8, fx.slice(tiled, (None, fx.Int32(4 * j) + g)), frag)
                raw.append(frag.load())
            return raw

        def load_qk(gt, row):
            return _cvt_qk(load_qk_raw(gt, row))

        qrow = qblk * fx.Int32(_SB) + r
        qrow_c = (qrow > last).select(last, qrow)
        qraw = load_qk_raw(g_q, qrow_c)

        neg_inf = fx.Float32(float("-inf"))
        zero = fx.Float32(0.0)
        m = neg_inf
        lsum = zero
        z4 = fx.Vector.from_elements([zero, zero, zero, zero], dtype=fx.Float32)
        o = [z4 for _ in range(V_DIM // 16)]
        def load_kv(kb):
            kb = (kb > qblk).select(qblk, kb)  # a fully masked block is skipped: read a cached one instead
            krow = kb * fx.Int32(_SB) + r
            krow = (krow > last).select(last, krow)
            kops = load_qk_raw(g_k, krow)
            # V^T operand: lane holds V[key 16kb + 4g + i][dim 16t + r]
            # dim remap: row m of d-tile t is dim 8m + t, so lane r reads dims 8r .. 8r + 7 of a key in one load
            vraw = []
            for i in fx.range_constexpr(4):
                vr = kb * fx.Int32(_SB) + g * fx.Int32(4) + fx.Int32(i)
                vr = (vr > last).select(last, vr)
                vt = fx.logical_divide(fx.slice(g_v2, (vr * fx.Int32(H) + h, None)), lay8)
                frag = fx.make_rmem_tensor(lay8, fx.BFloat16)
                fx.copy_atom_call(atom8, fx.slice(vt, (None, r)), frag)
                vraw.append(frag.load())
            return kops, vraw

        kbs = [w + fx.Int32(NW * it) for it in range(NIT)]
        # the first `depth` K/V blocks are in flight before Q is converted
        ring = [load_kv(kbs[i]) for i in range(min(depth, NIT))]
        qops = _cvt_qk8(qraw) if qk_fp8 else _cvt_qk(qraw)
        for it in fx.range_constexpr(NIT):
            kb = kbs[it]
            kops, vraw = ring.pop(0)
            if it + depth < NIT:
                ring.append(load_kv(kbs[it + depth]))
            o0, o1, o2, o3, o4, o5, o6, o7 = o
            if kb <= qblk:
                m, lsum, o0, o1, o2, o3, o4, o5, o6, o7 = _attn_step(
                    kb, kops, vraw, qops, qrow, last, g, scale2, m, lsum, [o0, o1, o2, o3, o4, o5, o6, o7])
            o = [o0, o1, o2, o3, o4, o5, o6, o7]

        lsum = lsum + lsum.shuffle_xor(fx.Int32(16), fx.Int32(64))
        lsum = lsum + lsum.shuffle_xor(fx.Int32(32), fx.Int32(64))
        # every wave's (m, l, O^T) to LDS; wave w merges d-tiles NT/NW * w .. in wave order
        lds = fx.SharedAllocator().allocate(SmallStorage).peek()
        s_o = lds.o.view(fx.make_layout((NW * 64 * NT, 4), (4, 1)))
        s_ml = lds.ml.view(fx.make_layout((NW * 64, 4), (4, 1)))
        cp4 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        slot = w * fx.Int32(64) + l
        # chunk c holds dims 32g + 4c .. 32g + 4c + 3 (o[t][v] is dim 32g + 8v + t)
        for c in fx.range_constexpr(NT):
            fr = fx.make_rmem_tensor(4, fx.Float32)
            fr.store(fx.Vector.from_elements([fx.Float32(o[4 * (c % 2) + i][c // 2]) for i in range(4)],
                                             dtype=fx.Float32))
            fx.copy(cp4, fr, fx.slice(s_o, (slot * fx.Int32(NT) + fx.Int32(c), None)))
        fr = fx.make_rmem_tensor(4, fx.Float32)
        fr.store(fx.Vector.from_elements([m, lsum, zero, zero], dtype=fx.Float32))
        fx.copy(cp4, fr, fx.slice(s_ml, (slot, None)))
        gpu.barrier()
        mls = []
        for j in fx.range_constexpr(NW):
            fr = fx.make_rmem_tensor(4, fx.Float32)
            fx.copy(cp4, fx.slice(s_ml, (fx.Int32(j * 64) + l, None)), fr)
            mls.append(fr.load())
        mm = fx.Float32(mls[0][0])
        for j in fx.range_constexpr(1, NW):
            mm = mm.maximumf(fx.Float32(mls[j][0]))
        wts = [fx.Float32(fx.rocdl.exp2(T.f32, (fx.Float32(mls[j][0]) - mm).ir_value())) for j in range(NW)]
        lt = zero
        for j in fx.range_constexpr(NW):
            lt = lt + wts[j] * fx.Float32(mls[j][1])
        inv = fx.Float32(fx.rocdl.rcp(T.f32, lt.ir_value()))
        row_lse = (mm + fx.Float32(fx.rocdl.log(T.f32, lt.ir_value()))) * _LN2
        if qrow <= last:
            orow = fx.logical_divide(fx.slice(g_o, (qrow * fx.Int32(H) + h, None)), lay4)
            for tt in fx.range_constexpr(NT // NW):
                t = w * fx.Int32(NT // NW) + fx.Int32(tt)
                acc = [zero, zero, zero, zero]
                for j in fx.range_constexpr(NW):
                    fr = fx.make_rmem_tensor(4, fx.Float32)
                    fx.copy(cp4, fx.slice(s_o, ((fx.Int32(j * 64) + l) * fx.Int32(NT) + t, None)), fr)
                    x = fr.load()
                    acc = [acc[i] + wts[j] * fx.Float32(x[i]) for i in range(4)]
                res = fx.make_rmem_tensor(lay4, fx.BFloat16)
                res.store(fx.Vector.from_elements([(acc[i] * inv).to(fx.BFloat16)
                                                   for i in fx.range_constexpr(4)], dtype=fx.BFloat16))
                fx.copy_atom_call(atom_o, res, fx.slice(orow, (None, fx.Int32(8) * g + t)))
            if (g == fx.Int32(0)) & (w == fx.Int32(0)):
                rocdl.raw_ptr_buffer_store(
                    row_lse.ir_value(), r_lse, ((qrow * fx.Int32(H) + h) * fx.Int32(4)).ir_value(),
                    fx.Int32(0).ir_value(),
                )

    @flyc.jit
    def launch(
        q: fx.Pointer, k: fx.Pointer, v: fx.Pointer, out: fx.Pointer, lse: fx.Pointer,
        n: fx.Int32, scale2: fx.Float32, n_blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):  # fmt: skip
        small_attn_kernel(q, k, v, out, lse, n, scale2).launch(
            grid=(n_blocks, 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    return launch


def _small_attn(q, k, v, output, lse, n, sm_scale):
    nblk = (n + _SB - 1) // _SB
    compile_small_attn(nblk, qk_fp8=nblk <= 17)(
        flyc.from_c_void_p(fx.BFloat16, q.data_ptr()), flyc.from_c_void_p(fx.BFloat16, k.data_ptr()),
        flyc.from_c_void_p(fx.BFloat16, v.data_ptr()), flyc.from_c_void_p(fx.BFloat16, output.data_ptr()),
        flyc.from_c_void_p(fx.Float32, lse.data_ptr()), n, sm_scale * _LOG2E, nblk * N_HEADS,
        fx.Stream(torch.cuda.current_stream(q.device)),
    )  # fmt: skip


def run(*, q, k, v, cu_seqlens_q, qkv_fp8, causal, cu_seqlens_k, sm_scale, output, lse):
    # one sequence (the workloads' sequence count), whose offsets the row counts fix
    n_q, n_kv = q.shape[0], k.shape[0]
    if (causal and qkv_fp8 and n_q == n_kv and 0 < n_q <= SMALL_N_MAX and cu_seqlens_q.shape[0] == 2
            and q.dtype == torch.bfloat16 and isinstance(sm_scale, float)
            and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
            and output.is_contiguous() and lse.is_contiguous()):
        _small_attn(q, k, v, output, lse, n_q, sm_scale)
        return
    from aiter import mla_prefill_ps_asm_fwd

    calls, one, n_partial, desc, n_tiles, launch, n_blocks = _plan(n_q, n_kv, causal, q.device)
    fp8 = torch.float8_e4m3fn
    if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
        nq, nk = q.numel(), k.numel()
        buf = torch.empty(nq + nk + v.numel(), dtype=fp8, device=q.device)
        qf, kf, vf = buf[:nq].view(q.shape), buf[nq : nq + nk].view(k.shape), buf[nq + nk :].view(v.shape)
        cast_fp8(q, k, v, qf, kf, vf, CAST_UNROLL)
    else:
        qf, kf, vf = q.to(fp8), k.to(fp8), v.to(fp8)
    logits = torch.empty((n_partial, N_HEADS, V_DIM), dtype=torch.float32, device=q.device)
    part_lse = torch.empty((n_partial, N_HEADS), dtype=torch.float32, device=q.device)
    for q0, q1, k0, k1, piece_causal, work_indptr, work_info, offsets_q, offsets_kv, indices, base, rows in calls:
        mla_prefill_ps_asm_fwd(
            qf[q0:q1], kf[k0:k1], vf[k0:k1], offsets_q, offsets_kv, indices, work_indptr, work_info, q1 - q0,
            sm_scale, piece_causal, logits[base : base + rows], part_lse[base : base + rows], output[q0:q1],
            one, one, one,
        )  # fmt: skip
    launch(
        flyc.from_c_void_p(fx.Float32, logits.data_ptr()),
        flyc.from_c_void_p(fx.Float32, part_lse.data_ptr()),
        flyc.from_c_void_p(fx.Int32, desc.data_ptr()),
        flyc.from_c_void_p(fx.BFloat16, output.data_ptr()),
        flyc.from_c_void_p(fx.Float32, lse.data_ptr()),
        n_partial * N_HEADS,
        n_q * N_HEADS,
        n_tiles,
        n_blocks,
        fx.Stream(torch.cuda.current_stream(output.device)),
    )
