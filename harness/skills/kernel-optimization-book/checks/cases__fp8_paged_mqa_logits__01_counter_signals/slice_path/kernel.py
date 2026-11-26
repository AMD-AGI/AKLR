"""FlyDSL fp8 paged MQA logits (DeepSeek-V4 indexer), gfx950.

logits[b, t] = sum_h weights[b, h] * relu(q[b, h] . k_t) * scale_t

``kv_cache`` is aiter's 16 x 16 preshuffled page: token ``t`` and dim ``d`` of a
page live at byte ``(t // 16) * 2048 + (d // 16) * 256 + (t % 16) * 16 + d % 16``
followed by the page's 64 fp32 scales at byte 8192.  A lane therefore holds the
32 contiguous dims of one token that a gfx950 ``mfma 16x16x128`` fp8 operand
wants, so each 16-token tile is four MFMAs (one per 16-head group) over two
128-bit buffer loads.  The accumulator lane (r = lane % 16, g = lane // 16)
holds heads ``16 * hg + 4 * g + v`` of token ``r``; the head sum is finished
with two ``permlane`` swaps, after which lane ``l`` owns token ``l`` of the page
and the workgroup's store is fully coalesced.
"""

import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import from_c_void_p
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import math as _math
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

_PAGE = 64
_HEADS = 64
_DIM = 128
_PAGE_BYTES = 8448
_KEY_BYTES = 8192
_WAVES = 4
_THREADS = 256
# Pages per workgroup slice the generic (untuned batch) heuristic aims for, and
# the ceiling on how many slices one request is cut into.
_TARGET_CHUNK = 32
_SPLIT_CAP = 512
# Workgroups the untuned heuristic aims a launch at: the device filled once.
_FILL = 2048
# Band mode only from this many pages a request: at 64 and 256 the slice path beats it (measured, b64 to
# b256: 0.77-0.88 of aiter in band mode, 0.93-1.06 sliced).
_BAND_MIN_BLOCKS = 1024
# gfx950 buffer-op cache policy immediate: bit 0 `sc0`, bit 1 `nt`, bit 4 `sc1`.
_CPOL_NT = 2
# Cache policy for the small-batch key stream.  Each 128 B key line is read by
# exactly one lane of one wave and never referenced again (at b1-b4 the launch
# touches at most 4 % of the 111670-page pool, so cross-workgroup reuse is
# noise), yet left cacheable every line allocates in L1 and in the LLC --
# churning exactly the miss-tracking resource the stream is waiting on.  `nt`
# marks them no-allocate so the stream flows through.  Only the small-batch
# body sets it: `band_kernel` exists to exploit L2 reuse, so `nt` would be
# actively wrong there, and it keeps batches 8 and up byte-identical.
_KEY_CPOL = _CPOL_NT


def _swap_pair(a, b, bit):
    """gfx950 permlane swap of the 16- or 32-lane halves of two f32 values."""
    i32 = ir.IntegerType.get_signless(32)
    ai = _arith.BitcastOp(i32, fx.as_ir_value(a)).result
    bi = _arith.BitcastOp(i32, fx.as_ir_value(b)).result
    op = _rocdl.permlane16_swap if bit == 4 else _rocdl.permlane32_swap
    pair = op(ir.Type.parse("!llvm.struct<(i32, i32)>"), ai, bi, False, True)
    parts = [_llvm.ExtractValueOp(i32, pair, [i]).result for i in range(2)]
    return [fx.Float32(_arith.BitcastOp(ir.F32Type.get(), v).result) for v in parts]


def _readlane(value, index):
    """``v_readlane_b32``: broadcast lane ``index`` of ``value`` to a scalar.

    ``index`` only has to be wave-uniform; the backend moves it into an SGPR
    itself when it is handed a VGPR that it can prove (or assume) uniform.
    """
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        _rocdl.readlane(i32, fx.as_ir_value(value), fx.as_ir_value(index))
    )


def _uniform(value):
    """``v_readfirstlane_b32`` of a wave-uniform value: a descriptor built from
    it stays in SGPRs rather than wrapping each access in a waterfall loop."""
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(_rocdl.readfirstlane(i32, fx.as_ir_value(value)))


def _rsrc(ptr, offset, nbytes):
    """Buffer descriptor over ``nbytes`` bytes from the 64-bit byte ``offset``
    into ``ptr``: accesses through it take 32-bit offsets from there, however
    large the tensor."""
    return rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(ptr + offset, num_records_bytes=nbytes)
    )


def _fma4(a, b, c):
    """``a * b + c`` on a vector<4xf32> as one ``math.fma``.

    Written as separate ops the head-group accumulation lowers to a mul plus an
    add per element, because fp32 contraction is not enabled by default.  The
    explicit fma halves that chain (two ``v_pk_fma_f32``) and, rounding once
    instead of twice, is also the slightly more accurate form.
    """
    return fx.Vector(
        _math.FmaOp(fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c)).result
    )


def _lane_group_sum(value):
    """Sum a value over the four 16-lane groups of a wave."""
    total = value
    for bit in (4, 5):
        lo, hi = _swap_pair(total, total, bit)
        total = lo + hi
    return total


def _lds_atomic_add(array, index, value):
    """``atomicAdd`` on one LDS word; returns the value it held before."""
    base = array.ptr if hasattr(array, "ptr") else array
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            fx.as_ir_value((base + index).llvm_ptr),
            fx.as_ir_value(value),
            _llvm.AtomicOrdering.monotonic,
        ).result
    )


def _cut(sp, n, split):
    """``sp * n // split``, where slice ``sp`` of ``split`` starts: in 64 bits,
    as the product passes int32 on long tables."""
    return fx.Int32(fx.Int64(sp) * fx.Int64(n) // split)


def _slice_plan(small, cl_rs, bt_rs, b, sp, wave, zero_i32, split, max_blocks):
    """Per-workgroup slice bounds plus the wave's first page id.

    Emitted from a plain Python helper so the build-time `small` predicate is a
    host branch: the traced kernel body has no `if`, and batches 8 and up get
    byte-identical code to before.

    Generic path: workgroup `sp` owns `[sp*npages/split, (sp+1)*npages/split)`.
    A ceil-sized chunk instead rounds every slice up and leaves the tail
    workgroups with nothing at all -- at b2 that idled a fifth of the grid while
    the busy waves carried an extra page.

    Small-batch path: the same partition taken over the *compile-time*
    `max_blocks` instead of the runtime `npages`.  That breaks the
    `CL -> npages -> start -> BT -> keys` chain which otherwise costs a whole
    exposed HBM round trip at the head of every workgroup (at b1 only two
    workgroups are resident per CU, so nothing else covers it): the block-table
    address is now a function of `sp`/`wave`/constants only and issues in the
    first cycles, concurrently with the context-length load rather than behind
    it.  `stop` still clamps to `npages`, so positions `[0, npages)` stay
    covered exactly once and disjointly for any `context_lens` -- only load
    balance, never the output, depends on the contexts being full.

    The page id is the first of two dependent round trips per page.  Issue the
    wave's first one ahead of the twelve query/weight prologue loads so it
    overlaps them, and carry the next one across the loop so the steady state
    has the block-table read in flight for a whole page of work.  Over-reading
    past the wave's range is safe: the request's descriptor carries its row's
    exact `num_records`, so an out-of-range load returns 0, and no page past
    `stop` is ever fetched.
    """
    load = rocdl.raw_ptr_buffer_load
    if small:
        start = _cut(sp, max_blocks, split) + wave
        hi = _cut(sp + 1, max_blocks, split)
        pid0 = fx.Int32(load(T.i32, bt_rs, start * 4, zero_i32))
        context = _uniform(load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32))
        npages = (context + (_PAGE - 1)) // _PAGE
        stop = (hi < npages).select(hi, npages)
    else:
        context = _uniform(load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32))
        npages = (context + (_PAGE - 1)) // _PAGE
        start = _cut(sp, npages, split) + wave
        stop = _cut(sp + 1, npages, split)
        pid0 = fx.Int32(load(T.i32, bt_rs, start * 4, zero_i32))
    return context, start, stop, pid0


def _key_pool(kv, kv_bytes):
    """``(kv_bytes, descriptor)`` over the pool while 32-bit offsets reach all
    of it, else ``(None, kv)``: past that `_issue_page` gives each page its own
    descriptor, which b1 pays about 4 % for."""
    if kv_bytes < 1 << 31:
        return kv_bytes, rocdl.get_buffer_rsrc(
            rocdl.make_buffer_ptr(kv, num_records_bytes=kv_bytes)
        )
    return None, kv


def _issue_page(ctx, pid, live=None, cpol=None):
    """Issue one page's scale load and its whole eight-load key burst.

    Split out of ``_page_body`` from the compute half so the load phase and the
    consume phase are separable; every caller runs them back-to-back, so the
    emitted instruction stream is unchanged.

    ``live`` false suppresses all nine loads: the pool descriptor's offset is
    aimed past its `num_records`, a page's own descriptor is left empty.

    ``cpol`` is the buffer-op cache policy immediate.  It is ``None`` -- i.e.
    the attribute is not emitted at all -- for every caller but the small-batch
    body, so batches 8 and up keep a byte-identical instruction stream.
    """
    (kv_bytes, kv), lane, r, g, zero_i32 = ctx[0], ctx[4], ctx[5], ctx[6], ctx[10]
    if kv_bytes is None:
        nbytes = _PAGE_BYTES
        if live is not None:
            nbytes = _uniform(live.select(fx.Int32(_PAGE_BYTES), zero_i32))
        kv_rs, pbase = _rsrc(kv, fx.Int64(_uniform(pid)) * _PAGE_BYTES, nbytes), 0
    else:
        kv_rs, pbase = kv, pid * _PAGE_BYTES
        if live is not None:
            pbase = live.select(pbase, fx.Int32(kv_bytes))
    # The page's dequant scales are non-negative magnitudes, so
    # relu(acc * s) * w == s * relu(acc) * w and the head sum and the
    # cross-lane sum are both linear: one coalesced 256 B load of the whole
    # page's scales and one multiply after the reduction replace four 64 B
    # loads and sixty-four multiplies.  Issued here, ~1000 cycles before use.
    page_scale = fx.Float32(
        rocdl.raw_ptr_buffer_load(
            T.f32, kv_rs, pbase + (_KEY_BYTES + lane * 4), zero_i32, aux=cpol
        )
    )
    # Phase 1: issue the page's whole key burst (eight `buffer_load_dwordx4`)
    # and every address computation up front, so the per-tile scheduling
    # barriers below cannot pull a load down into a tile region and collapse
    # the memory parallelism.
    kfrags = []
    for j in range_constexpr(4):
        koff = pbase + (j * 2048 + g * 512 + r * 16)
        klo = fx.Vector(
            rocdl.raw_ptr_buffer_load(T.i32x4, kv_rs, koff, zero_i32, aux=cpol)
        )
        khi = fx.Vector(
            rocdl.raw_ptr_buffer_load(T.i32x4, kv_rs, koff + 256, zero_i32, aux=cpol)
        )
        kfrags.append(klo.shuffle(khi, [0, 1, 2, 3, 4, 5, 6, 7]))
    return kfrags, page_scale


def _page_compute(ctx, kfrags, page_scale, pos):
    """Consume one page's loaded fragments: 16 MFMAs, reduction, store.

    ``ctx`` carries the per-workgroup invariants the scheduling paths below
    build differently; everything from here down is identical between them, so
    the arithmetic (and therefore the output) is bit-for-bit the same whichever
    workgroup ends up owning a given page.
    """
    (
        kv, out, qfrag, wfrag, lane, r, g, context,
        max_seq, b, zero_i32, unity, zero4,
    ) = ctx  # fmt: skip
    # Phase 2: one token tile at a time.  Left to itself the scheduler hoists
    # all sixteen MFMAs ahead of the accumulation chain, keeping sixty relu'd
    # results live at once; a barrier between tiles caps the live set at one
    # tile's four results and keeps the kernel at eight waves per SIMD.
    tiles = []
    for j in range_constexpr(4):
        rocdl.sched_barrier(0)
        kfrag = kfrags[j]
        # Peel the first head group: seeding with `zero4` leaves four
        # `x + 0.0` adds that fp32 cannot fold away (-0.0 + 0.0 = 0.0).
        total = None
        for hg in range_constexpr(4):
            acc = fx.Vector(
                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    T.f32x4,
                    [qfrag[hg], kfrag, zero4, 0, 0, 0, unity, 0, unity],
                )
            )
            relu = fx.Vector(acc.maximumf(zero4))
            total = (
                relu * wfrag[hg] if total is None else _fma4(relu, wfrag[hg], total)
            )
        tiles.append(_lane_group_sum(total.reduce("add")))
    value = tiles[0]
    for j in range_constexpr(1, 4):
        value = (g == j).select(tiles[j], value)
    value = value * page_scale
    token = pos * _PAGE + lane
    value = (token < context).select(value, fx.Float32(float("-inf")))
    # Non-temporal store.  The logits are written once and never read again by
    # this kernel, but at b256 they are 256 MiB of traffic streaming through
    # the same last-level cache that has to hold the key working set -- left
    # cacheable the write stream evicts that set about once per launch.  `nt`
    # (CPol bit 1) marks the line no-allocate, so the output flows to memory
    # without displacing the pages another workgroup is about to re-reference.
    # The page's own descriptor: a row may pass 4 GB.
    out_rs = _rsrc(
        out, (fx.Int64(b) * max_seq + fx.Int64(_uniform(pos)) * _PAGE) * 4, _PAGE * 4
    )
    rocdl.raw_ptr_buffer_store(
        fx.as_ir_value(value),
        out_rs,
        fx.as_ir_value(lane * 4),
        fx.as_ir_value(zero_i32),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), _CPOL_NT),
    )


def _page_body(ctx, pid, pos):
    """Emit one page's work: scales, key burst, 16 MFMAs, reduction, store."""
    kfrags, page_scale = _issue_page(ctx, pid)
    _page_compute(ctx, kfrags, page_scale, pos)


@functools.cache
def _build(batch, max_blocks, max_seq, n_pages, page_size, preshuffled):
    """Compile the kernel for one set of axes; cached by them."""
    if int(page_size) != _PAGE or not preshuffled:
        raise ValueError("kernel needs page_size 64 and preshuffled keys")
    batch = int(batch)
    max_blocks = int(max_blocks)
    max_seq = int(max_seq)
    n_pages = int(n_pages)
    # Each request's page list is cut into `split` slices, one workgroup each.
    # The old rule sized the grid to fill the device exactly once (2048 blocks)
    # and capped the slice count at 512.  Measured, that is well short of the
    # best point for every batch here: oversubscribing the device -- 16-to-32
    # page slices, four to eight pages per wave, 4k to 64k workgroups -- hides
    # the dispatch ramp and the per-request tail behind other workgroups and is
    # worth 2-4 % on b16 and above.  Past that the slices get short enough that
    # the ramp itself dominates again (b256 loses 12 % at `split = 512`), so the
    # knee is measured per batch rather than extrapolated.
    split_table = {1: 512, 2: 256, 4: 128, 16: 256, 32: 128, 64: 128, 128: 128, 256: 256}
    # Band mode.  Every request draws its pages from the same 111670-page pool,
    # so at b256 the launch touches each distinct page ~9.4 times -- but a
    # workgroup that owns a contiguous *position* slice sees a uniform random
    # sample of the whole pool, so the ~2048 co-resident workgroups spray over
    # all 943 MB of it and essentially none of that re-reference is captured.
    # In band mode workgroup `sp` instead owns `{pos : band(BT[b][pos]) == sp}`
    # with `band(pid) = pid * split // n_pages`, and the grid is launched
    # request-fastest so the co-resident workgroups sit in a handful of bands --
    # a window of the key pool small enough for the last-level cache to hold
    # while the re-references land on it.  `band` is a total function of
    # the page id and the `sp` axis covers every band, so each (request,
    # position) is still processed exactly once and the result is bit-identical.
    # The price is one extra scan of the request's 16 KB block table per
    # workgroup; below b64 there is too little cross-request re-reference to pay
    # for it, so those batches keep the contiguous-slice path untouched.
    # 128 bands is the measured knee on all three, and stays the knee after the
    # prepass below made the band width free of scan cost: re-measured there,
    # 64 and 256 bands still lose 3-12 %.  What the width really trades is
    # pages per workgroup against workgroups per band, not scan length.
    band_table = {64: 128, 128: 128, 256: 128}
    # Bucket prepass.  The band filter used to be a per-workgroup scan of the
    # request's whole 16 KB block table: `split` workgroups each read all of it
    # to find the ~1/split of positions they own, so the table alone was ~11 %
    # of the launch's memory traffic and, worse, pinned the band width -- a
    # narrower band (the thing that would make the key window fit in L2) cost a
    # proportionally longer scan, which is why 64 and 256 bands both lost.
    # A tiny prepass kernel breaks that coupling.  One workgroup per request
    # bucket-sorts the block table by band (LDS histogram, in-LDS prefix sum,
    # LDS-atomic scatter) into `ORD`, with `OFF` holding the band boundaries.
    # The main kernel then reads only its own band's ~`npages/split` entries,
    # so the table is read twice per launch instead of `split` times and the
    # band width becomes a free parameter.  The sort is a permutation of each
    # request's positions, and `_page_body` has no cross-page state and writes
    # a position-disjoint slice of the output, so the result is bit-identical
    # whatever order the buckets come out in.
    # A hit list entry packs `pid | pos << _PS` into one i32 word, and the band path computes
    # `probe * split` with `probe <= n_pages`: a pool or a table too large for either takes the
    # contiguous-slice path instead.
    _PS = max(1, (n_pages - 1).bit_length())
    _PSZ = 1 << _PS
    band = (
        False  # kbcheck variant: band path off, every batch takes the slice path
        and batch in band_table
        and max_blocks >= _BAND_MIN_BLOCKS
        and _PS + max(1, (max_blocks - 1).bit_length()) <= 31
        and n_pages * band_table[batch] < (1 << 31)
    )
    # XCD-aligned band placement.  The eight XCDs each own a private 4 MB L2 and
    # the dispatcher hands out consecutive workgroups round-robin across them,
    # so with `grid = (batch, split)` and `batch` a multiple of eight the XCD
    # index is a pure function of the *request* axis: every XCD ends up touching
    # every band and so replicates the whole co-resident key window in its own
    # L2.  Relabelling which logical `(request, band)` a block owns fixes that
    # without moving a single byte: `band % A == xcd // s`, so a band is read by
    # one group of `s` XCDs only, and the per-XCD footprint drops by `A = 8 / s`.
    # `s` trades that against metadata: at `s = 1` one XCD hosts all `batch`
    # requests' block tables and queries.  Both maps are bijections, so each
    # (request, position) is still processed exactly once and the output is
    # bit-identical.
    xcd_s_table = {64: 1, 128: 1, 256: 1}
    xcd_s = xcd_s_table.get(batch, 8) if band else 8
    if batch % 8 or not band:
        xcd_s = 8
    xcd_a = 8 // xcd_s
    if band:
        split = band_table[batch]
        assert split % xcd_a == 0
        # Free build-time proof that the relabelling is a bijection.
        seen = set()
        for bx in range(batch):
            for spy in range(split):
                c, bb = bx % 8, bx // 8
                a, d = c // xcd_s, c % xcd_s
                u, v = spy // xcd_a, spy % xcd_a
                seen.add((bb * 8 + d * xcd_a + v, u * xcd_a + a))
        assert len(seen) == batch * split
    else:
        # Untuned batches: _TARGET_CHUNK-page slices, but enough of them to give the device _FILL
        # workgroups on a narrow table, and no more than _FILL on a wide one, whose idle workgroups
        # are what a short context pays for.
        split = split_table.get(
            batch,
            min(max(-(-max_blocks // _TARGET_CHUNK), -(-_FILL // batch)), max(1, _FILL // batch), _SPLIT_CAP),
        )
        # A slice of fewer than `_WAVES` pages would leave waves of it idle.
        split = max(1, min(split, -(-max_blocks // _WAVES)))
    # Small-batch build switch.  Batches 8 and up keep the existing traced body
    # byte for byte; only 1/2/4 take the latency-oriented variants below.
    small = (not band) and batch <= 4
    if small:
        # the small-batch body's slice fits in a wave (below), however long the table
        split = max(split, -(-max_blocks // 64))
    # The small-batch body keeps the workgroup's whole page-id list in one
    # register (lane `l` holds position `wg_base + l`), so the slice has to fit
    # in a wave.  512/256/128 slices of 4097 pages give 9/17/33 -- comfortably
    # inside 64, but assert it so a future split retune cannot silently drop
    # pages.
    _slice_len = max(
        ((sp + 1) * max_blocks) // split - (sp * max_blocks) // split
        for sp in range(split)
    ) if small else 0
    if small:
        assert _slice_len <= 64, (split, _slice_len)
    # The prepass histogram is padded up to a whole number of 256-wide passes
    # so the Hillis-Steele scan below needs no tail guard; the padding counts
    # stay zero and the running sum walks straight through them.
    _HPAD = max(_THREADS, -(-split // _THREADS) * _THREADS)
    _NSTEP = (_HPAD - 1).bit_length()
    _HCH = _HPAD // _THREADS
    # A request's block table row, and its row of `ORD`, take 32-bit offsets
    # from their own descriptor; a page's logits from theirs.
    row_bytes = max_blocks * 4
    ord_bytes = batch * row_bytes
    off_bytes = batch * (split + 1) * 4
    kv_bytes = n_pages * _PAGE_BYTES
    q_bytes = batch * _HEADS * _DIM
    w_bytes = batch * _HEADS * 4
    bt_bytes = batch * row_bytes
    cl_bytes = batch * 4

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def logits_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        r = lane % 16
        g = lane // 16
        b = fx.block_idx.y
        sp = fx.block_idx.x

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        bt_rs = _rsrc(BT, fx.Int64(b) * row_bytes, row_bytes)

        zero_i32 = fx.Int32(0)
        unity = fx.Int32(127)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        context, start, stop, pid0 = _slice_plan(
            small, cl_rs, bt_rs, b, sp, wave, zero_i32, split, max_blocks
        )

        qfrag = []
        wfrag = []
        for hg in range_constexpr(4):
            base = (b * _HEADS + hg * 16 + r) * _DIM + g * 32
            lo = fx.Vector(
                rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base), zero_i32)
            )
            hi = fx.Vector(
                rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base + 16), zero_i32)
            )
            qfrag.append(lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7]))
            woff = (b * _HEADS + hg * 16 + g * 4) * 4
            wfrag.append(
                fx.Vector(
                    rocdl.raw_ptr_buffer_load(T.f32x4, w_rs, fx.Int32(woff), zero_i32)
                )
            )

        for page, state in range(start, stop, _WAVES, init=[pid0]):
            pos = fx.Int32(page)
            pid = fx.Int32(state[0])
            nxt = fx.Int32(
                rocdl.raw_ptr_buffer_load(T.i32, bt_rs, (pos + _WAVES) * 4, zero_i32)
            )
            # Pin that load to the top of the body.  Left alone the scheduler
            # sinks it past every key load and the store -- so the next
            # iteration's `s_waitcnt` for it degenerates to `vmcnt(0)` and the
            # whole block-table round trip sits exposed on the critical path.
            # Issued first it is the oldest outstanding load, and the wait
            # becomes `vmcnt(N)` with a page of work already covering it.
            rocdl.sched_barrier(0)
            ctx = (
                keys, OUT, qfrag, wfrag, lane, r, g, context,
                max_seq, b, zero_i32, unity, zero4,
            )  # fmt: skip
            _page_body(ctx, pid, pos)
            yield [nxt]

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def small_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
    ):
        """Latency-oriented body for batches 1/2/4.

        Same partition as `logits_kernel`'s small path -- workgroup `sp` owns
        the compile-time slice `[sp*max_blocks/split, (sp+1)*max_blocks/split)`
        of positions, clamped to the request's real page count -- but the
        block table is read *once* per workgroup instead of once per page.
        The slice is at most 64 entries, so a single `buffer_load_dword` with
        lane `l` reading position `wg_base + l` puts the whole list in one
        VGPR; each iteration then extracts its page id with `v_readlane_b32`
        on the wave-uniform index `pos - wg_base`.

        That removes, per page, one 256-byte-wide VMEM return used for four
        bytes, the loop-carried `yield` that kept it alive across the backedge,
        and the `sched_barrier` that existed only to stop the scheduler sinking
        it.  It also turns the page base into a scalar, so all eight key
        addresses are ready in the first cycles of the iteration.  Arithmetic
        is untouched, so the output is bit-identical.
        """
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        r = lane % 16
        g = lane // 16
        b = fx.block_idx.y
        sp = fx.block_idx.x

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        bt_rs = _rsrc(BT, fx.Int64(b) * row_bytes, row_bytes)

        zero_i32 = fx.Int32(0)
        unity = fx.Int32(127)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        # Both of these depend on the block index only, so they issue in the
        # first cycles, concurrently with each other and with the twelve
        # query/weight loads below -- no `CL -> npages -> BT` serialization.
        wg_base = _cut(sp, max_blocks, split)
        pids = fx.Int32(
            rocdl.raw_ptr_buffer_load(T.i32, bt_rs, (wg_base + lane) * 4, zero_i32)
        )
        context = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32)
        )
        npages = (context + (_PAGE - 1)) // _PAGE
        hi = _cut(sp + 1, max_blocks, split)
        stop = (hi < npages).select(hi, npages)

        qfrag = []
        wfrag = []
        for hg in range_constexpr(4):
            base = (b * _HEADS + hg * 16 + r) * _DIM + g * 32
            lo = fx.Vector(
                rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base), zero_i32)
            )
            qhi = fx.Vector(
                rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base + 16), zero_i32)
            )
            qfrag.append(lo.shuffle(qhi, [0, 1, 2, 3, 4, 5, 6, 7]))
            woff = (b * _HEADS + hg * 16 + g * 4) * 4
            wfrag.append(
                fx.Vector(
                    rocdl.raw_ptr_buffer_load(T.f32x4, w_rs, fx.Int32(woff), zero_i32)
                )
            )

        ctx = (
            keys, OUT, qfrag, wfrag, lane, r, g, context,
            max_seq, b, zero_i32, unity, zero4,
        )  # fmt: skip

        # Depth-2 cross-page pipeline.  Without it a wave's lifetime is a chain
        # of `read page id -> load keys -> compute` round trips with exactly one
        # page in flight; at b1 a wave only owns two pages, so two cold HBM
        # round trips are fully exposed and nothing covers either.  Issuing the
        # next page's nine loads *before* consuming the current one's puts two
        # pages in flight at all times, so the whole slice costs one key round
        # trip plus the compute, not one round trip per page.
        #
        # The page-id list is already resident in `pids`, so the look-ahead
        # costs no extra memory traffic -- only the 33 VGPRs that carry the
        # in-flight fragments across the backedge (~89 total, still two
        # workgroups per SIMD).  Arithmetic is untouched: `_page_compute` sees
        # exactly the same fragments in the same order, so the output stays
        # bit-identical.
        #
        # The look-ahead past the wave's last page is made free rather than
        # branched around: `pos >= stop` points its loads past the descriptor's
        # exact `num_records`, which kills all nine in the address unit with no
        # HBM traffic and no cache pollution.  The suppressed page is never
        # computed or stored -- the loop bound is unchanged -- so no output
        # guard is needed.
        pos0 = wg_base + wave
        kf0, ps0 = _issue_page(
            ctx, _readlane(pids, pos0 - wg_base), pos0 < stop, _KEY_CPOL
        )

        for page, state in range(
            wg_base + wave, stop, _WAVES, init=list(kf0) + [ps0]
        ):
            pos = fx.Int32(page)
            cur = [fx.Vector(fx.as_ir_value(state[j])) for j in range(4)]
            cur_scale = fx.Float32(fx.as_ir_value(state[4]))
            ahead = pos + _WAVES
            nkf, nps = _issue_page(
                ctx, _readlane(pids, ahead - wg_base), ahead < stop, _KEY_CPOL
            )
            # Pin the look-ahead burst above this page's compute: left alone the
            # scheduler sinks it below the tile barriers and the pipeline
            # collapses back to one page in flight.
            rocdl.sched_barrier(0)
            _page_compute(ctx, cur, cur_scale, pos)
            yield list(nkf) + [nps]

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def band_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
        ORD: fx.Pointer,
        OFF: fx.Pointer,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        r = lane % 16
        g = lane // 16
        # Request fastest, band slowest: the co-resident workgroups then share a
        # handful of `sp` values and so a handful of page bands.  The low three
        # bits of the linear block id pick the XCD; moving them from the request
        # axis onto the band axis (`xcd_s < 8`) makes each XCD's L2 hold only
        # `1 / xcd_a` of the window instead of all of it.
        # One form for every `xcd_s`: at `xcd_s = 8` (`xcd_a = 1`) it folds back
        # to the identity `b = block_idx.x, sp = block_idx.y`, so there is no
        # second code path and no traced `if`.
        _c = fx.block_idx.x % 8
        _blk = fx.block_idx.x // 8
        _spy = fx.block_idx.y
        b = _blk * 8 + (_c % xcd_s) * xcd_a + _spy % xcd_a
        sp = (_spy // xcd_a) * xcd_a + _c // xcd_s

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        ord_rs = _rsrc(ORD, fx.Int64(b) * row_bytes, row_bytes)
        off_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(OFF, num_records_bytes=off_bytes))

        zero_i32 = fx.Int32(0)
        unity = fx.Int32(127)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        context = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32)
        )

        qfrag = []
        wfrag = []
        for hg in range_constexpr(4):
            base = (b * _HEADS + hg * 16 + r) * _DIM + g * 32
            qlo = fx.Vector(
                rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base), zero_i32)
            )
            qhi = fx.Vector(
                rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base + 16), zero_i32)
            )
            qfrag.append(qlo.shuffle(qhi, [0, 1, 2, 3, 4, 5, 6, 7]))
            woff = (b * _HEADS + hg * 16 + g * 4) * 4
            wfrag.append(
                fx.Vector(
                    rocdl.raw_ptr_buffer_load(T.f32x4, w_rs, fx.Int32(woff), zero_i32)
                )
            )

        ctx = (
            keys, OUT, qfrag, wfrag, lane, r, g, context,
            max_seq, b, zero_i32, unity, zero4,
        )  # fmt: skip

        # Walk this band's bucket.  `OFF[b][sp] .. OFF[b][sp+1]` is the slice of
        # `ORD[b]` the prepass filled with this band's packed (page id,
        # position) words, so the whole block-table scan collapses to two
        # scalar loads and one entry read per page.  The next entry is carried
        # across the loop and pinned to the top of the body for the same reason
        # the old scan was: left alone the scheduler sinks it past the key
        # burst and the following `s_waitcnt` degenerates to `vmcnt(0)`.
        obase = fx.Int32(b * (split + 1)) + sp
        lo = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, off_rs, obase * 4, zero_i32)
        )
        hi = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, off_rs, (obase + 1) * 4, zero_i32)
        )
        begin = lo + wave
        w0 = fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, ord_rs, begin * 4, zero_i32))
        for j, jstate in range(begin, hi, _WAVES, init=[w0]):
            word = _uniform(jstate[0])
            nxt = fx.Int32(
                rocdl.raw_ptr_buffer_load(
                    T.i32, ord_rs, (fx.Int32(j) + _WAVES) * 4, zero_i32
                )
            )
            rocdl.sched_barrier(0)
            _page_body(ctx, word & (_PSZ - 1), word >> _PS)
            yield [nxt]

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def sort_kernel(
        CL: fx.Pointer,
        BT: fx.Pointer,
        ORD: fx.Pointer,
        OFF: fx.Pointer,
    ):
        """Bucket-sort one request's block table by band id."""
        tid = fx.thread_idx.x
        b = fx.block_idx.x
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        bt_rs = _rsrc(BT, fx.Int64(b) * row_bytes, row_bytes)
        ord_rs = _rsrc(ORD, fx.Int64(b) * row_bytes, row_bytes)
        off_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(OFF, num_records_bytes=off_bytes))
        zero_i32 = fx.Int32(0)
        one_i32 = fx.Int32(1)

        context = fx.Int32(
            rocdl.raw_ptr_buffer_load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32)
        )
        npages = (context + (_PAGE - 1)) // _PAGE
        hist = (
            fx.SharedAllocator()
            .allocate(
                fx.Struct[
                    "h" : fx.Array[fx.Int32, _HPAD],
                    "c" : fx.Array[fx.Int32, _HPAD],
                ]
            )
            .peek()
        )
        for ch in range_constexpr(_HCH):
            hist.h[tid + ch * _THREADS] = zero_i32
        fx.barrier()

        for i, _s0 in range(tid, npages, _THREADS, init=[zero_i32]):
            pid = fx.Int32(
                rocdl.raw_ptr_buffer_load(T.i32, bt_rs, fx.Int32(i) * 4, zero_i32)
            )
            _lds_atomic_add(hist.h, (pid * split) // n_pages, one_i32)
            yield [zero_i32]
        fx.barrier()

        for ch in range_constexpr(_HCH):
            hist.c[tid + ch * _THREADS] = hist.h[tid + ch * _THREADS]
        fx.barrier()
        # Hillis-Steele inclusive scan over the padded histogram.
        for d in range_constexpr(_NSTEP):
            step = 1 << d
            vals = []
            for ch in range_constexpr(_HCH):
                i = tid + ch * _THREADS
                back = i - step
                prev = (back >= 0).select(
                    hist.h[(back >= 0).select(back, zero_i32)], zero_i32
                )
                vals.append(hist.h[i] + prev)
            fx.barrier()
            for ch in range_constexpr(_HCH):
                hist.h[tid + ch * _THREADS] = vals[ch]
            fx.barrier()

        # Publish the band boundaries and rewind each bucket to its start.
        obase = fx.Int32(b * (split + 1))
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(zero_i32),
            off_rs,
            fx.as_ir_value(obase * 4),
            fx.as_ir_value(zero_i32),
        )
        for ch in range_constexpr(_HCH):
            i = tid + ch * _THREADS
            inc = hist.h[i]
            # Padding lanes aim their store past the buffer's `num_records`,
            # where the hardware drops it -- no tail branch.
            dst = (i < split).select(obase + 1 + i, fx.Int32(batch * (split + 1)))
            rocdl.raw_ptr_buffer_store(
                fx.as_ir_value(inc),
                off_rs,
                fx.as_ir_value(dst * 4),
                fx.as_ir_value(zero_i32),
            )
            hist.h[i] = inc - hist.c[i]
        fx.barrier()

        for i, _s1 in range(tid, npages, _THREADS, init=[zero_i32]):
            ii = fx.Int32(i)
            pid = fx.Int32(
                rocdl.raw_ptr_buffer_load(T.i32, bt_rs, ii * 4, zero_i32)
            )
            slot = _lds_atomic_add(hist.h, (pid * split) // n_pages, one_i32)
            rocdl.raw_ptr_buffer_store(
                fx.as_ir_value(pid + ii * _PSZ),
                ord_rs,
                fx.as_ir_value(slot * 4),
                fx.as_ir_value(zero_i32),
            )
            yield [zero_i32]

    # Pick the path and its grid in Python, outside anything traced.
    grid = (batch, split, 1) if band else (split, batch, 1)

    if band:
        # Scratch for the prepass: the bucketed (page id, position) words and
        # the per-request band boundaries.  Allocated once per compiled shape
        # and kept alive by the `_build` cache, so the hot path and any CUDA
        # graph capture see fixed addresses.
        order = torch.empty(ord_bytes, dtype=torch.uint8, device="cuda")
        offsets = torch.empty(off_bytes, dtype=torch.uint8, device="cuda")

        @flyc.jit
        def launch(
            Q: fx.Pointer,
            KV: fx.Pointer,
            WT: fx.Pointer,
            CL: fx.Pointer,
            BT: fx.Pointer,
            OUT: fx.Pointer,
            ORD: fx.Pointer,
            OFF: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),
        ):
            sort_kernel(CL, BT, ORD, OFF).launch(
                grid=(batch, 1, 1), block=(_THREADS, 1, 1), stream=stream
            )
            band_kernel(Q, KV, WT, CL, BT, OUT, ORD, OFF).launch(
                grid=grid, block=(_THREADS, 1, 1), stream=stream
            )

    else:
        order = None
        offsets = None
        # Host-side pick, so batches 8 and up keep `logits_kernel` byte for byte.
        body = small_kernel if small else logits_kernel

        @flyc.jit
        def launch(
            Q: fx.Pointer,
            KV: fx.Pointer,
            WT: fx.Pointer,
            CL: fx.Pointer,
            BT: fx.Pointer,
            OUT: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),
        ):
            body(Q, KV, WT, CL, BT, OUT).launch(
                grid=grid, block=(_THREADS, 1, 1), stream=stream
            )

    # Pre-compile so the hot path skips the JIT's signature bind and cache key.
    # The warm-up launch sees zeroed context lengths, so it walks no page and
    # touches only the query, weight and block-table scratch; the key pool and
    # the output stay null.
    #
    # The block table is backed by real zeroed memory rather than a null
    # pointer: it is the one input a workgroup reads *before* it knows its page
    # count, so whether the load lands above or below the `start < stop`
    # early-exit is up to the scheduler.  The small-batch body's page-id
    # prefetch makes that load live into the prologue, and the backend duly
    # hoists it -- a null base would then be dereferenced in range.
    scratch = torch.empty(
        max(q_bytes, w_bytes, cl_bytes, bt_bytes), dtype=torch.uint8, device="cuda"
    )
    scratch.fill_(0)
    warm = from_c_void_p(fx.Int8, scratch.data_ptr(), assumed_align=16)
    null = from_c_void_p(fx.Int8, 0, assumed_align=16)
    args = [warm, null, warm, warm, warm, null]
    tail = ()
    if band:
        args += [
            from_c_void_p(fx.Int8, order.data_ptr(), assumed_align=16),
            from_c_void_p(fx.Int8, offsets.data_ptr(), assumed_align=16),
        ]
        tail = (order.data_ptr(), offsets.data_ptr())
    compiled = flyc.compile(launch, *args, fx.Stream(torch.cuda.current_stream()))
    return compiled, tail, (order, offsets, scratch)


def run(
    *,
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    logits,
    page_size,
    preshuffled,
):
    """Write each request's weighted relu logits over its paged fp8 keys."""
    launch, tail, _keep = _build(
        q.shape[0],
        block_tables.shape[1],
        logits.shape[1],
        kv_cache.shape[0],
        page_size,
        preshuffled,
    )
    # `flyc.compile` bakes the argument types in, so the hot call only has to
    # supply the runtime values the ABI slots read: a raw address per pointer
    # and a raw handle for the stream.  Re-wrapping each address in a fresh
    # `from_c_void_p` object costs about two microseconds of Python per launch,
    # and at b=1 the kernel itself only runs for about ten -- with the launch
    # latency sitting inside the timed region, that is the single largest
    # addressable cost in the small-batch case.  Naming the device on the
    # stream query skips an ambient current-device lookup for another one.
    launch(
        q.data_ptr(),
        kv_cache.data_ptr(),
        weights.data_ptr(),
        context_lens.data_ptr(),
        block_tables.data_ptr(),
        logits.data_ptr(),
        *tail,
        torch.cuda.current_stream(q.get_device()).cuda_stream,
    )


def build_fp8_paged_mqa_logits_module():
    """Return this schema's entry point."""
    return run
