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
_HEADS = 32
_HG = _HEADS // 16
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
# Cache policy for the b1/b2 key stream.  Each 128 B key line is read by
# exactly one lane of one wave and never referenced again (at b1/b2 the launch
# touches at most 20 % of the 50264-page pool, so cross-workgroup reuse is
# noise), yet left cacheable every line allocates in L1 and in the LLC --
# churning exactly the miss-tracking resource the stream is waiting on.  `nt`
# marks them no-allocate so the stream flows through.  Only the small-batch
# body at b1/b2 sets it: from b4 the repeats are worth caching, and
# `band_kernel` exists to exploit L2 reuse, so `nt` would be wrong there.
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


def _fence():
    """An empty side-effecting asm statement: a hard scheduling boundary.

    `sched_barrier(0)` alone does not stop the backend from sinking a page's
    look-ahead burst (whose only use is the loop backedge) below the next
    page's compute; nothing moves across an asm with side effects."""
    _llvm.inline_asm(None, [], "", "", has_side_effects=True)
    rocdl.sched_barrier(0)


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


def _page_compute(ctx, kfrags, page_scale, pos, live=None):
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
        for hg in range_constexpr(_HG):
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
        tiles.append(total.reduce("add"))
    # Transpose-reduce of the four tiles across the four 16-lane groups: tile
    # `j`'s partial for token `r` sits in lane `16 g + r` for every `g`, and
    # lane `l` wants tile `l // 16` summed over `g`.  A 32-lane swap of the
    # pairs (0, 2) and (1, 3) folds the wave halves and leaves tiles 0/1 in the
    # low half and 2/3 in the high half; one 16-lane swap of the two sums then
    # folds the rows and leaves tile `g` in row `g`: three swaps and three adds
    # instead of a full four-group sum per tile plus a select chain.
    a, c = _swap_pair(tiles[0], tiles[2], 5)
    x = a + c
    a, c = _swap_pair(tiles[1], tiles[3], 5)
    y = a + c
    a, c = _swap_pair(x, y, 4)
    value = (a + c) * page_scale
    value = (lane < context - pos * _PAGE).select(value, fx.Float32(float("-inf")))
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
    # A dead page (``live`` false) aims its store at the descriptor's
    # `num_records`, where the hardware drops it.
    soff = lane * 4
    if live is not None:
        soff = soff + live.select(zero_i32, fx.Int32(_PAGE * 4))
    rocdl.raw_ptr_buffer_store(
        fx.as_ir_value(value),
        out_rs,
        fx.as_ir_value(soff),
        fx.as_ir_value(zero_i32),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), _CPOL_NT),
    )


def _pingpong_init(ctx, first, stop, entry, cpol=None):
    """Prologue of the two-pages-in-flight walk (see `_pingpong_step`)."""
    pid0, _ = entry(first)
    kfa0, psa0 = _issue_page(ctx, pid0, first < stop, cpol)
    return list(kfa0) + [psa0]


def _pingpong_step(ctx, j, st, stop, entry, cpol=None, bstep=_WAVES):
    """One trip of the walk over positions ``first, first + _WAVES, ... < stop``,
    two pages at a time; returns the loop-carried state.

    ``entry(i)`` gives the ``(page id, position)`` of index ``i``.  Page B's
    nine loads are issued before page A is consumed and the next A's before B
    is, so a wave always has a page of key loads in flight behind the one it
    computes, and the carried A set is dead before its successor is loaded,
    so the backedge needs no fragment copies.  Indices at or past ``stop`` are
    dead: their loads and their store are aimed past the descriptors'
    `num_records`.  (The `for` itself has to sit in the kernel body, where
    FlyDSL lowers it to a loop.)
    """
    ja = fx.Int32(j)
    kfa = [fx.Vector(fx.as_ir_value(st[k])) for k in range(4)]
    psa = fx.Float32(fx.as_ir_value(st[4]))
    jb = ja + bstep
    liveb = jb < stop
    pidb, posb = entry(jb)
    kfb, psb = _issue_page(ctx, pidb, liveb, cpol)
    _fence()
    _, posa = entry(ja)
    _page_compute(ctx, kfa, psa, posa)
    jn = ja + 2 * _WAVES
    pidn, _ = entry(jn)
    kfn, psn = _issue_page(ctx, pidn, jn < stop, cpol)
    _fence()
    _page_compute(ctx, kfb, psb, posb, liveb)
    return list(kfn) + [psn]


def _load_qw(q_rs, w_rs, b, r, g, zero_i32):
    """Request ``b``'s query fragments (two head groups) and head weights."""
    qfrag = []
    wfrag = []
    for hg in range_constexpr(_HG):
        base = (b * _HEADS + hg * 16 + r) * _DIM + g * 32
        lo = fx.Vector(rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base), zero_i32))
        hi = fx.Vector(
            rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(base + 16), zero_i32)
        )
        qfrag.append(lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7]))
        woff = (b * _HEADS + hg * 16 + g * 4) * 4
        wfrag.append(
            fx.Vector(rocdl.raw_ptr_buffer_load(T.f32x4, w_rs, fx.Int32(woff), zero_i32))
        )
    return qfrag, wfrag


def _load_qs(qs_rs, w_rs, b, lane, g, zero_i32, with_w=True):
    """`_load_qw` from the prepass's lane-ordered copy of the query: the
    same bytes per lane, but each load is one contiguous 1 KB per wave."""
    qfrag = []
    wfrag = []
    for hg in range_constexpr(_HG):
        base = b * (_HEADS * _DIM) + (hg * 128 + lane) * 16
        lo = fx.Vector(rocdl.raw_ptr_buffer_load(T.i32x4, qs_rs, fx.Int32(base), zero_i32))
        hi = fx.Vector(
            rocdl.raw_ptr_buffer_load(T.i32x4, qs_rs, fx.Int32(base + 1024), zero_i32)
        )
        qfrag.append(lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7]))
        if with_w:
            woff = (b * _HEADS + hg * 16 + g * 4) * 4
            wfrag.append(
                fx.Vector(rocdl.raw_ptr_buffer_load(T.f32x4, w_rs, fx.Int32(woff), zero_i32))
            )
    return qfrag, wfrag


def _deep_body(ctx, pids, wg_base, wave, stop, nk, cpol):
    """Issue all ``nk`` pages of the wave (positions ``wg_base + wave + 4k``),
    then consume them in order; a page at or past ``stop`` is dead."""
    pend = []
    for k in range_constexpr(nk):
        i = wg_base + wave + k * _WAVES
        live = i < stop
        pid = _readlane(pids, (i - wg_base) & 63)
        kf, ps = _issue_page(ctx, pid, live, cpol)
        pend.append((kf, ps, i, live))
    _fence()
    for k in range_constexpr(nk):
        kf, ps, i, live = pend[k]
        _page_compute(ctx, kf, ps, i, live)
        _fence()


def _first(pair, base, wave, sp):
    if pair == 0:
        return base + wave
    if pair == 1:
        return base + 2 * wave
    return base + 2 * ((wave + sp) & 3)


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
    split_table = {1: 256, 2: 128, 4: 256, 8: 256, 16: 256, 32: 128, 64: 128, 128: 128, 256: 256}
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
    # Band counts are measured per batch at 32 heads (a 4845-page table over a
    # 50264-page pool) for the fused filter, where every band workgroup reads
    # its request's whole row: 128 at b12, 64 at b16, 208 at b24 and 144 at
    # b36/b48, with b16's 32 at two position slices (128 and 160 each lose 0.3-0.6 % at b36/b48, 192 and 224 lose at
    # b24, 144 ties at b12 and 48 loses at b16; 256 and 384 lose once the
    # filter is per workgroup).  Below b12 the slice path wins.  What the width trades is pages per workgroup and row reads
    # against workgroups per band.
    band_table = {12: 128, 16: 32, 24: 208, 36: 144, 48: 144}
    # Two pages in flight per wave (`_pingpong`) costs ~30 VGPRs, one wave per
    # SIMD: measured a win at b12/b16 and a loss at b24-b48.
    band_pipe = batch in (12, 16)
    # Pair-interleaved ping-pong: a wave's two in-flight pages are adjacent
    # entries (`base + 2 * w' + {0, 1} + 8 k`, `w'` the wave id rotated by the
    # workgroup's slice), so a short list leaves at most one dead page per
    # chunk and the extra trips do not always fall on wave 0.
    _pair = 2
    _bstep = 1
    # Ascending page order inside each bucket.  The prepass histograms on
    # `split * sub` sub-bins, so a bucket comes out ordered by sub-band and the
    # co-resident workgroups of a band (one per request) sweep its pages in the
    # same direction at the same time: the live key window is a slice of the
    # band rather than all of it.  `sub` measured per batch: 8 at b12-b24 and
    # 16 at b36/b48 (4 / 16 / 32 each lose somewhere).
    band_sub = {12: 8, 16: 8, 24: 8, 36: 16, 48: 16}
    # Position slices per (request, band): workgroup `(b, s, band)` filters and
    # walks only positions `[s * _L, (s + 1) * _L)` of its request's row, so each
    # workgroup scans half the row and the grid has twice the workgroups for the
    # dispatcher to balance the binomial bucket sizes with.  Measured: 2 slices
    # win at b12 (128 bands) and at b16 with 32 bands; 3 or 4 slices, 2 slices at
    # b24-b48 (at 208/144 or at half those bands) and a sliced band path at b8
    # (64 x 3, 32 x 6) all lose.
    band_slices = {12: 2, 16: 2}
    nsl = 1
    sub = 1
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
        batch in band_table
        and max_blocks >= _BAND_MIN_BLOCKS
        and _PS + max(1, (max_blocks - 1).bit_length()) <= 31
        and n_pages * band_table[batch] < (1 << 31)
    )
    # Page-major band path (`pmajor_kernel`): one workgroup per page band, fed by
    # the `sort_kernel` prepass at `sub = 1`, that loads each page once for all
    # the requests referring to it.  Measured (sort + walk, us): b36 117.4 at
    # 768 bands against 120.1 on `fband1` (896 / 1024 lose); b24 loses at
    # 512 / 768 / 1024 / 1536 (101.5 at best against 98.4), b16 at 768.
    pmajor_table = {36: 768, 48: 768}
    pmajor = (
        band
        and batch in pmajor_table
        and batch <= 64
        and n_pages * pmajor_table[batch] < (1 << 31)
    )
    # Reference word: request << _PB | position.  Band width bound (padded) and
    # references per sorting round.
    _PB = max(1, (max_blocks - 1).bit_length())
    _PMW = 64
    _PMR = 512
    # Per-page cost, in references, the page-major wave split charges a page.
    _PMA = 4
    # Key cache policy of the page-major body: each page is loaded once per
    # launch there, so its key lines are marked no-allocate (`nt`) and the
    # stream flows past the L2 that serves the re-read query lines (measured
    # at b48: 132.6 vs 134.9 us; `sc1` alone does nothing, `nt` on the
    # request-major band kernels, which live on L2 key reuse, loses 40-90 %).
    _PMC = _CPOL_NT
    _PWN = -(-(batch * _HEADS) // _THREADS) * _THREADS
    if pmajor:
        _PMW = -(-(-(-n_pages // pmajor_table[batch]) + 1) // 64) * 64
        assert _PMW <= _THREADS and _PB + 6 <= 31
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
    if band:
        split = band_table[batch]
        # Sub-bins per band for the prepass (ascending page order in a bucket).
        sub = band_sub.get(batch, 1)
        while sub > 1 and n_pages * split * sub >= (1 << 31):
            sub //= 2
        nsl = band_slices.get(batch, 1)
        assert split % 8 == 0
        # Build-time proof that the XCD-pinned relabelling is a bijection.
        seen = set()
        for lin in range(batch * split * nsl):
            c, k = lin % 8, lin // 8
            bs = k % (batch * nsl)
            seen.add((bs % batch, bs // batch, (k // (batch * nsl)) * 8 + c))
        assert len(seen) == batch * split * nsl
    if pmajor:
        split = pmajor_table[batch]
        sub = 1
        nsl = 1
    if not band:
        # Untuned batches: _TARGET_CHUNK-page slices, but enough of them to give the device _FILL
        # workgroups on a narrow table, and no more than _FILL on a wide one, whose idle workgroups
        # are what a short context pays for.
        split = split_table.get(
            batch,
            min(max(-(-max_blocks // _TARGET_CHUNK), -(-_FILL // batch)), max(1, _FILL // batch), _SPLIT_CAP),
        )
        # A slice of fewer than `_WAVES` pages would leave waves of it idle.
        split = max(1, min(split, -(-max_blocks // _WAVES)))
    # Small-batch build switch: batches 1 to 8 take the latency-oriented body
    # below (`logits_kernel` is the generic slice path for untuned batches).
    small = (not band) and batch <= 8
    # b1 issues the wave's whole slice up front (`deep_kernel`): at one wave
    # per SIMD nothing else covers its round trips.  Measured a tie at b2/b4/b8.
    deep = small and batch == 1
    # b1/b2 stream their keys `nt`; at b4 the launch re-reads enough of the
    # 50264-page pool that leaving the lines cacheable measured faster.
    key_cpol = _KEY_CPOL if batch <= 2 else None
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
    _DK = -(-_slice_len // _WAVES)
    # The prepass histogram is padded up to a whole number of 256-wide passes
    # so the Hillis-Steele scan below needs no tail guard; the padding counts
    # stay zero and the running sum walks straight through them.
    # One slot past the last sub-bin (index `split * sub`) is the sink the prepass
    # aims out-of-range table entries at, so it needs no branch either.
    _NBIN = split * sub
    _SUBL = sub.bit_length() - 1
    assert 1 << _SUBL == sub and sub <= 64
    # Fused bucket filter (`fband_kernel`): each band workgroup filters its
    # request's block-table row itself, so the separate sort launch -- about
    # 6 us of b12's 73 -- is gone.  Its list lives in LDS, so it needs the row
    # to fit; the two-launch prepass path stays for longer tables.
    fused = band and not pmajor and (max_blocks + 256) * 4 <= 48 * 1024
    _HPAD = max(_THREADS, -(-(_NBIN + 1) // _THREADS) * _THREADS)
    # Block-table entries each prepass thread owns.
    _NB = -(-max_blocks // _THREADS)
    _L = -(-max_blocks // nsl)
    _NBF = -(-_L // _THREADS)
    _HCH = _HPAD // _THREADS
    # A request's block table row, and its row of `ORD`, take 32-bit offsets
    # from their own descriptor; a page's logits from theirs.
    row_bytes = max_blocks * 4
    ord_bytes = batch * row_bytes
    off_bytes = batch * (split + 1) * 4
    kv_bytes = n_pages * _PAGE_BYTES
    # Pages per wave the page-major body warms the cache with during its sort
    # (none when the pool needs a descriptor per page).
    _PMP = 1 if kv_bytes < 1 << 31 else 0
    # Which page of its run each page-major wave warms, counted from the run's
    # nominal start (a quarter of the band apart; a run is ~16 pages at b48).
    # A warmed page's key burst hits L2 when the wave reaches it, which is what
    # shortens the walk: the next page's keys drain behind each reference's
    # query wait (in-order vmcnt), so every page left cold exposes its HBM
    # round trip.  Measured at b48 (sort + walk, us): 0 -> 131.5, 1 -> 130.8,
    # 6 -> 129.3, 8-12 -> ~128 with the sort-launch warming below, 16 (the
    # next wave's start) -> 131.4; a second page (stride 5) gains nothing.
    _PMO = 11
    # Warming workgroups the sort launch adds behind its `batch` sort blocks:
    # while the 48 sort blocks run (~7 us) the other CUs touch one page of
    # every page-major wave's run (page `_PFO` of it) into the XCD's L2 the
    # band will run on.  Measured at b48: 128 blocks (64 -> +2.8 us, 96 ->
    # +0.9, 192 -> +0.2, 256 -> +3.0 on the sort launch); offset 0 -> 130.8,
    # 3 -> 128.3, 4-6 -> ~127.9; two pages per wave lengthen the sort launch
    # by ~4 us for ~2 us of walk.
    _NPF = 128 if (pmajor and kv_bytes < 1 << 31) else 0
    _PFO = 6
    assert _NPF % 8 == 0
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
        # MFMA scale operands: immediate 0 with op_sel 0 is the unscaled form,
        # which LLVM selects as plain `v_mfma_f32_16x16x128_f8f6f4` (no
        # `v_mfma_ld_scale` prefix, no scale VGPR).
        unity = fx.Int32(0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        context, start, stop, pid0 = _slice_plan(
            small, cl_rs, bt_rs, b, sp, wave, zero_i32, split, max_blocks
        )

        qfrag = []
        wfrag = []
        for hg in range_constexpr(_HG):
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
    def deep_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
    ):
        """Small-batch body that issues the wave's whole slice up front: every
        page's nine loads, then each page's compute in order, so the wave's
        round trips overlap instead of being paid two at a time."""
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
        unity = fx.Int32(0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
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
        qfrag, wfrag = _load_qw(q_rs, w_rs, b, r, g, zero_i32)
        ctx = (
            keys, OUT, qfrag, wfrag, lane, r, g, context,
            max_seq, b, zero_i32, unity, zero4,
        )  # fmt: skip
        _deep_body(ctx, pids, wg_base, wave, stop, _DK, key_cpol)

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def small_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
    ):
        """Latency-oriented body for batches 1 to 8.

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
        # MFMA scale operands: immediate 0 with op_sel 0 is the unscaled form,
        # which LLVM selects as plain `v_mfma_f32_16x16x128_f8f6f4` (no
        # `v_mfma_ld_scale` prefix, no scale VGPR).
        unity = fx.Int32(0)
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
        for hg in range_constexpr(_HG):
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

        # Two pages in flight per wave (`_pingpong_step`).  Without it a wave's
        # lifetime is a chain of `read page id -> load keys -> compute` round
        # trips with exactly one page in flight; at b1 a wave only owns two or
        # three pages, so those cold HBM round trips are fully exposed.  The
        # page-id list is already resident in `pids`, so the look-ahead costs
        # no extra memory traffic.  A look-ahead past the wave's last page is
        # made free rather than branched around: its loads and its store are
        # aimed past the descriptors' exact `num_records`.
        def entry(i):
            return _readlane(pids, (i - wg_base) & 63), i

        e0 = _first(_pair, wg_base, wave, sp)
        for j, st in range(
            e0, stop, 2 * _WAVES, init=_pingpong_init(ctx, e0, stop, entry, key_cpol)
        ):
            yield _pingpong_step(ctx, j, st, stop, entry, key_cpol, _bstep)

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
        QS: fx.Pointer,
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
        _k = fx.block_idx.x // 8
        b = _k % batch
        sp = (_k // batch) * 8 + _c

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        ord_rs = _rsrc(ORD, fx.Int64(b) * row_bytes, row_bytes)
        off_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(OFF, num_records_bytes=off_bytes))

        zero_i32 = fx.Int32(0)
        # MFMA scale operands: immediate 0 with op_sel 0 is the unscaled form,
        # which LLVM selects as plain `v_mfma_f32_16x16x128_f8f6f4` (no
        # `v_mfma_ld_scale` prefix, no scale VGPR).
        unity = fx.Int32(0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        context = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32)
        )

        qfrag = []
        wfrag = []
        for hg in range_constexpr(_HG):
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
        if band_pipe:
            # The bucket is read 64 entries at a time into one VGPR (lane `l`
            # holds entry `c0 + l`); page ids come out by `v_readlane`.
            for c0 in range(lo, hi, 64):
                c0 = fx.Int32(c0)
                words = fx.Int32(
                    rocdl.raw_ptr_buffer_load(T.i32, ord_rs, (c0 + lane) * 4, zero_i32)
                )
                cnext = c0 + 64
                cend = (hi < cnext).select(hi, cnext)

                def entry(i, c0=c0, words=words):
                    w = _readlane(words, (i - c0) & 63)
                    return w & (_PSZ - 1), w >> _PS

                e0 = _first(_pair, c0, wave, sp)
                for j, st in range(
                    e0, cend, 2 * _WAVES, init=_pingpong_init(ctx, e0, cend, entry)
                ):
                    yield _pingpong_step(ctx, j, st, cend, entry, None, _bstep)
        else:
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

    def _decode(_c, _k):
        """(request, first position of the slice, band) of a band workgroup."""
        if nsl == 1:
            return _k % batch, 0, (_k // batch) * 8 + _c
        _bs = _k % (batch * nsl)
        return _bs % batch, (_bs // batch) * _L, (_k // (batch * nsl)) * 8 + _c

    def _clip(npages, s0):
        """The request's page count clipped to the end of slice `s0`."""
        if nsl == 1:
            return npages
        send = s0 + _L
        return (send < npages).select(send, npages)

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def fband_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
    ):
        """Band body with the bucket filter fused in: the workgroup reads its
        request's block table row, keeps the entries of its own band and
        counting-sorts them by sub-band in LDS, then walks them two pages in
        flight exactly like `band_kernel`."""
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        r = lane % 16
        g = lane // 16
        _c = fx.block_idx.x % 8
        _k = fx.block_idx.x // 8
        b, s0, sp = _decode(_c, _k)

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        bt_rs = _rsrc(BT, fx.Int64(b) * row_bytes, row_bytes)
        zero_i32 = fx.Int32(0)
        one_i32 = fx.Int32(1)
        unity = fx.Int32(0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = (
            fx.SharedAllocator()
            .allocate(
                fx.Struct[
                    "cnt" : fx.Array[fx.Int32, 128],
                    "pre" : fx.Array[fx.Int32, 64],
                    "lst" : fx.Array[fx.Int32, _L + 64],
                ]
            )
            .peek()
        )
        lds.cnt[tid % 128] = zero_i32
        pids = []
        for c in range_constexpr(_NBF):
            i = s0 + tid + c * _THREADS
            pids.append(
                fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, bt_rs, fx.Int32(i) * 4, zero_i32))
            )
        context = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32)
        )
        npages = (context + (_PAGE - 1)) // _PAGE
        npages = _clip(npages, s0)
        qfrag, wfrag = _load_qw(q_rs, w_rs, b, r, g, zero_i32)
        fx.barrier()
        slots = []
        ranks = []
        for c in range_constexpr(_NBF):
            i = s0 + tid + c * _THREADS
            fine = (pids[c] * _NBIN) // n_pages
            hit = (i < npages) & ((fine >> _SUBL) == sp)
            # A miss counts into a private per-lane dummy slot.
            slot = hit.select(fine & (sub - 1), fx.Int32(64) + lane)
            slots.append(slot)
            ranks.append(_lds_atomic_add(lds.cnt, slot, one_i32))
        fx.barrier()
        st = tid % sub
        pre = zero_i32
        total = zero_i32
        for s_ in range_constexpr(sub):
            cv = lds.cnt[s_]
            pre = pre + (fx.Int32(s_) < st).select(cv, zero_i32)
            total = total + cv
        lds.pre[st] = pre
        fx.barrier()
        for c in range_constexpr(_NBF):
            i = s0 + tid + c * _THREADS
            hitc = slots[c] < 64
            dst = hitc.select(lds.pre[slots[c] & 63] + ranks[c], fx.Int32(_L) + lane)
            lds.lst[dst] = pids[c] | (fx.Int32(i) << _PS)
        fx.barrier()
        total = _uniform(total)

        ctx = (
            keys, OUT, qfrag, wfrag, lane, r, g, context,
            max_seq, b, zero_i32, unity, zero4,
        )  # fmt: skip
        for c0 in range(0, total, 64):
            c0 = fx.Int32(c0)
            words = lds.lst[c0 + lane]
            cnext = c0 + 64
            cend = (total < cnext).select(total, cnext)

            def entry(i, c0=c0, words=words):
                w = _readlane(words, (i - c0) & 63)
                return w & (_PSZ - 1), w >> _PS

            e0 = _first(_pair, c0, wave, sp)
            for j, stt in range(
                e0, cend, 2 * _WAVES, init=_pingpong_init(ctx, e0, cend, entry)
            ):
                yield _pingpong_step(ctx, j, stt, cend, entry, None, _bstep)

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def fband1_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
    ):
        """Band body with the bucket filter fused in: the workgroup reads its
        request's block table row, keeps the entries of its own band and
        counting-sorts them by sub-band in LDS, then walks them two pages in
        flight exactly like `band_kernel`."""
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        r = lane % 16
        g = lane // 16
        _c = fx.block_idx.x % 8
        _k = fx.block_idx.x // 8
        b, s0, sp = _decode(_c, _k)

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        bt_rs = _rsrc(BT, fx.Int64(b) * row_bytes, row_bytes)
        zero_i32 = fx.Int32(0)
        one_i32 = fx.Int32(1)
        unity = fx.Int32(0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        lds = (
            fx.SharedAllocator()
            .allocate(
                fx.Struct[
                    "cnt" : fx.Array[fx.Int32, 128],
                    "pre" : fx.Array[fx.Int32, 64],
                    "lst" : fx.Array[fx.Int32, _L + 64],
                ]
            )
            .peek()
        )
        lds.cnt[tid % 128] = zero_i32
        pids = []
        for c in range_constexpr(_NBF):
            i = s0 + tid + c * _THREADS
            pids.append(
                fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, bt_rs, fx.Int32(i) * 4, zero_i32))
            )
        context = _uniform(
            rocdl.raw_ptr_buffer_load(T.i32, cl_rs, fx.Int32(b * 4), zero_i32)
        )
        npages = (context + (_PAGE - 1)) // _PAGE
        npages = _clip(npages, s0)
        qfrag, wfrag = _load_qw(q_rs, w_rs, b, r, g, zero_i32)
        fx.barrier()
        slots = []
        ranks = []
        for c in range_constexpr(_NBF):
            i = s0 + tid + c * _THREADS
            fine = (pids[c] * _NBIN) // n_pages
            hit = (i < npages) & ((fine >> _SUBL) == sp)
            # A miss counts into a private per-lane dummy slot.
            slot = hit.select(fine & (sub - 1), fx.Int32(64) + lane)
            slots.append(slot)
            ranks.append(_lds_atomic_add(lds.cnt, slot, one_i32))
        fx.barrier()
        st = tid % sub
        pre = zero_i32
        total = zero_i32
        for s_ in range_constexpr(sub):
            cv = lds.cnt[s_]
            pre = pre + (fx.Int32(s_) < st).select(cv, zero_i32)
            total = total + cv
        lds.pre[st] = pre
        fx.barrier()
        for c in range_constexpr(_NBF):
            i = s0 + tid + c * _THREADS
            hitc = slots[c] < 64
            dst = hitc.select(lds.pre[slots[c] & 63] + ranks[c], fx.Int32(_L) + lane)
            lds.lst[dst] = pids[c] | (fx.Int32(i) << _PS)
        fx.barrier()
        total = _uniform(total)

        ctx = (
            keys, OUT, qfrag, wfrag, lane, r, g, context,
            max_seq, b, zero_i32, unity, zero4,
        )  # fmt: skip
        for j in range(wave, total, _WAVES):
            word = _uniform(lds.lst[fx.Int32(j)])
            _page_body(ctx, word & (_PSZ - 1), word >> _PS)

    def _sort_body(tid, b, Q, CL, BT, ORD, OFF, QS):
        """Bucket-sort request `b`'s block table by band id."""
        if pmajor:
            # Lane-ordered copy of the request's query for `_load_qs`: unit
            # `u = (hg * 2 + half) * 64 + lane` holds the 16 bytes lane
            # `lane` reads of head group `hg`.
            q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
            qs_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(QS, num_records_bytes=q_bytes))
            ul = tid % 64
            src = (
                b * (_HEADS * _DIM)
                + ((tid // 128) * 16 + ul % 16) * _DIM
                + (ul // 16) * 32
                + ((tid // 64) % 2) * 16
            )
            qv = rocdl.raw_ptr_buffer_load(T.i32x4, q_rs, fx.Int32(src), fx.Int32(0))
            rocdl.raw_ptr_buffer_store(
                qv,
                qs_rs,
                fx.as_ir_value(fx.Int32(b * (_HEADS * _DIM) + tid * 16)),
                fx.as_ir_value(fx.Int32(0)),
            )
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

        # Every block-table entry this thread owns is loaded once, all at the
        # same time, and kept in registers for both passes: a loop with one
        # load per trip pays a dependent memory round trip per entry, twice.
        # Entries past the request's page count go to the sink bin `split`.
        bins = []
        valid = []
        pids = []
        for c in range_constexpr(_NB):
            i = tid + c * _THREADS
            pid = fx.Int32(
                rocdl.raw_ptr_buffer_load(T.i32, bt_rs, fx.Int32(i) * 4, zero_i32)
            )
            pids.append(pid)
            valid.append(i < npages)
        for c in range_constexpr(_NB):
            bins.append(valid[c].select((pids[c] * _NBIN) // n_pages, fx.Int32(_NBIN)))
            _lds_atomic_add(hist.h, bins[c], one_i32)
        fx.barrier()

        # Two-level exclusive scan: thread `t` owns the `_HCH` contiguous bins
        # from `t * _HCH`, scans them serially in registers, and a Hillis-Steele
        # scan over the 256 thread totals (in `c`) gives each its offset -- eight
        # steps whatever the bin count, where a scan over the whole padded
        # histogram took `log2(_HPAD)` steps of `_HCH` bins each.
        cnts = [hist.h[tid * _HCH + k] for k in range_constexpr(_HCH)]
        local = []
        run = zero_i32
        for k in range_constexpr(_HCH):
            local.append(run)
            run = run + cnts[k]
        hist.c[tid] = run
        fx.barrier()
        for d in range_constexpr(8):
            step = 1 << d
            back = tid - step
            prev = (back >= 0).select(hist.c[(back >= 0).select(back, zero_i32)], zero_i32)
            val = hist.c[tid] + prev
            fx.barrier()
            hist.c[tid] = val
            fx.barrier()
        base = hist.c[tid] - run

        # Publish the band boundaries and rewind each bucket to its start.
        obase = fx.Int32(b * (split + 1))
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(zero_i32),
            off_rs,
            fx.as_ir_value(obase * 4),
            fx.as_ir_value(zero_i32),
        )
        for k in range_constexpr(_HCH):
            i = tid * _HCH + k
            start = base + local[k]
            # A band ends at its last sub-bin, floor(floor(x * sub) / sub) =
            # floor(x); every other bin, and the padding, aims its store past
            # the buffer's `num_records`, where the hardware drops it.
            last = ((i + 1) % sub == 0) & (i < _NBIN)
            dst = last.select(obase + (i + 1) // sub, fx.Int32(batch * (split + 1)))
            rocdl.raw_ptr_buffer_store(
                fx.as_ir_value(start + cnts[k]),
                off_rs,
                fx.as_ir_value(dst * 4),
                fx.as_ir_value(zero_i32),
            )
            hist.h[i] = start
        fx.barrier()

        for c in range_constexpr(_NB):
            ii = fx.Int32(tid + c * _THREADS)
            slot = _lds_atomic_add(hist.h, bins[c], one_i32)
            # A sink entry's store is aimed past the row's `num_records`.
            dst = valid[c].select(slot, fx.Int32(max_blocks))
            rocdl.raw_ptr_buffer_store(
                fx.as_ir_value(pids[c] + ii * _PSZ),
                ord_rs,
                fx.as_ir_value(dst * 4),
                fx.as_ir_value(zero_i32),
            )

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def sort_kernel(
        Q: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        ORD: fx.Pointer,
        OFF: fx.Pointer,
        QS: fx.Pointer,
        KVW: fx.Pointer,
    ):
        """Bucket-sort one request's block table by band id (blocks below
        `batch`); the blocks past it warm the page-major walk's key lines."""
        tid = fx.thread_idx.x
        b = fx.block_idx.x
        if _NPF:
            if b < batch:
                _sort_body(tid, b, Q, CL, BT, ORD, OFF, QS)
            else:
                wl = []
                # Warming block `b >= batch`: one dword per 128 B line of page
                # `_PFO` of each page-major wave's run, for the bands `k` with
                # `k % 8 == b % 8` (both launches go round-robin over the eight
                # XCDs, so the lines land in the L2 that band runs on).  The
                # warm-up compile launches with a null pool: the descriptor is
                # empty then, so every warming load is dropped.
                i64 = ir.IntegerType.get_signless(64)
                kva = fx.Int64(_llvm.PtrToIntOp(i64, fx.as_ir_value(KVW.llvm_ptr if hasattr(KVW, "llvm_ptr") else KVW)).result)
                kvn = _uniform((kva != fx.Int64(0)).select(fx.Int32(kv_bytes), fx.Int32(0)))
                kvw = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(KVW, num_records_bytes=kvn))
                pi = b - batch
                pw = tid // 64
                pl = tid % 64
                xc = (b % 8)
                vg = (pi // 8) * _WAVES + pw
                live_b = pi >= 0
                nband = split // 8
                n_x = nband * _WAVES
                nw = (_NPF // 8) * _WAVES
                for jj in range_constexpr(-(-n_x // nw)):
                    t = vg + jj * nw
                    rem = t % (nband * _WAVES)
                    kb = xc + 8 * (rem // _WAVES)
                    ww = rem % _WAVES
                    plo_ = (kb * n_pages + (split - 1)) // split
                    phi_ = ((kb + 1) * n_pages + (split - 1)) // split
                    wd = phi_ - plo_
                    pj = (ww * wd) // _WAVES + _PFO
                    okp = live_b & (t < n_x) & (pj < wd)
                    pb = okp.select((plo_ + pj) * _PAGE_BYTES, fx.Int32(kv_bytes))
                    for o in range_constexpr(2):
                        lo_ = pl * 128 if o == 0 else _KEY_BYTES + (pl % 2) * 128
                        wl.append(fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, kvw, pb + lo_, fx.Int32(0))))
                # Keep the warming loads: their values are otherwise dead.
                _llvm.inline_asm(
                    None,
                    [fx.as_ir_value(v) for v in wl],
                    "",
                    ",".join(["v"] * len(wl)),
                    has_side_effects=True,
                )
        else:
            _sort_body(tid, b, Q, CL, BT, ORD, OFF, QS)

    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def pmajor_kernel(
        Q: fx.Pointer,
        KV: fx.Pointer,
        WT: fx.Pointer,
        CL: fx.Pointer,
        BT: fx.Pointer,
        OUT: fx.Pointer,
        ORD: fx.Pointer,
        OFF: fx.Pointer,
        QS: fx.Pointer,
    ):
        """Page-major band body: workgroup `k` owns the pages of band `k` and
        every (request, position) that refers to one of them.  It gathers the
        band's bucket of every request from `ORD`/`OFF`, counting-sorts the
        references by page in LDS, then loads each page's keys once and runs
        `_page_compute` for each reference with that request's query."""
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        r = lane % 16
        g = lane // 16
        k = fx.block_idx.x
        plo = (k * n_pages + (split - 1)) // split
        phi = ((k + 1) * n_pages + (split - 1)) // split
        width = _uniform(phi - plo)
        plo = _uniform(plo)

        q_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(Q, num_records_bytes=q_bytes))
        keys = _key_pool(KV, kv_bytes)
        w_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(WT, num_records_bytes=w_bytes))
        cl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(CL, num_records_bytes=cl_bytes))
        ord_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ORD, num_records_bytes=ord_bytes))
        off_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(OFF, num_records_bytes=off_bytes))
        qs_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(QS, num_records_bytes=q_bytes))
        zero_i32 = fx.Int32(0)
        one_i32 = fx.Int32(1)
        unity = fx.Int32(0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
        load = rocdl.raw_ptr_buffer_load

        lds = (
            fx.SharedAllocator()
            .allocate(
                fx.Struct[
                    "rb" : fx.Array[fx.Int32, 64],
                    "wt" : fx.Array[fx.Float32, _PWN],
                    "h" : fx.Array[fx.Int32, _PMW + 64],
                    "hp" : fx.Array[fx.Int32, _PMW + 64],
                    "lst" : fx.Array[fx.Int32, _PMR + 64],
                ]
            )
            .peek()
        )
        # Lane `l` of every wave: request `l`'s bucket of this band and its context.
        oidx = lane * (split + 1) + k
        bs = fx.Int32(load(T.i32, off_rs, oidx * 4, zero_i32))
        be = fx.Int32(load(T.i32, off_rs, (oidx + 1) * 4, zero_i32))
        cl_v = fx.Int32(load(T.i32, cl_rs, lane * 4, zero_i32))
        cnt = be - bs
        pre_v = zero_i32
        total = zero_i32
        for bb in range_constexpr(batch):
            cv = _readlane(cnt, bb)
            pre_v = pre_v + (fx.Int32(bb) < lane).select(cv, zero_i32)
            total = total + cv
        total = _uniform(total)
        # Entry `e` of the band's concatenated list, owned by request `b`, sits
        # at ORD word `rb[b] + e`.
        lds.rb[lane] = lane * max_blocks + bs - pre_v
        # Every request's head weights, staged once per workgroup.
        for c in range_constexpr(_PWN // _THREADS):
            wi = tid + c * _THREADS
            lds.wt[wi] = fx.Float32(load(T.f32, w_rs, wi * 4, zero_i32))

        for base in range(0, total, _PMR):
            base = fx.Int32(base)
            lds.h[tid % (_PMW + 64)] = zero_i32
            fx.barrier()
            slots = []
            ranks = []
            packs = []
            runs = [_readlane(pre_v, bb) for bb in range_constexpr(batch)]
            words = []
            bsels = []
            for c in range_constexpr(_PMR // _THREADS):
                e = base + tid + c * _THREADS
                valid = e < total
                bsel = zero_i32
                for bb in range_constexpr(1, batch):
                    bsel = (e >= runs[bb]).select(fx.Int32(bb), bsel)
                widx = lds.rb[bsel] + e
                woff = valid.select(widx * 4, fx.Int32(ord_bytes))
                words.append(fx.Int32(load(T.i32, ord_rs, woff, zero_i32)))
                bsels.append(bsel)
            # Warm the cache with the pages each wave is likely to start on
            # (a quarter of the band apart) while the sort below runs: until
            # it ends nothing else keeps HBM busy.  One dword per 128 B line,
            # issued after the ORD gather so no wait of the sort drains them.
            warm = []
            for p in range_constexpr(_PMP):
                pj = (wave * width) // _WAVES + p + _PMO
                pb = (pj < width).select((plo + pj) * _PAGE_BYTES, fx.Int32(kv_bytes))
                for o in range_constexpr(2):
                    lo_ = lane * 128 if o == 0 else _KEY_BYTES + (lane % 2) * 128
                    warm.append(fx.Int32(load(T.i32, keys[1], pb + lo_, zero_i32)))
            for c in range_constexpr(_PMR // _THREADS):
                e = base + tid + c * _THREADS
                valid = e < total
                bsel = bsels[c]
                word = words[c]
                pbin = (word & (_PSZ - 1)) - plo
                ok = valid & (pbin >= 0) & (pbin < _PMW)
                slot = ok.select(pbin, fx.Int32(_PMW) + lane)
                slots.append(slot)
                ranks.append(_lds_atomic_add(lds.h, slot, one_i32))
                packs.append((bsel << _PB) | (word >> _PS))
            fx.barrier()
            st = tid % _PMW
            pre = zero_i32
            tot = zero_i32
            for s_ in range_constexpr(_PMW):
                cv = lds.h[s_]
                pre = pre + (fx.Int32(s_) < st).select(cv, zero_i32)
                tot = tot + cv
            lds.hp[st] = pre
            lds.hp[_PMW] = tot
            fx.barrier()
            for c in range_constexpr(_PMR // _THREADS):
                hitc = slots[c] < _PMW
                dst = hitc.select(
                    lds.hp[hitc.select(slots[c], zero_i32)] + ranks[c],
                    fx.Int32(_PMR) + lane,
                )
                lds.lst[dst] = packs[c]
            fx.barrier()

            ictx = (keys, OUT, None, None, lane, r, g, None, max_seq, None, zero_i32, unity, zero4)

            def ref_qw(i):
                pk = _uniform(lds.lst[fx.Int32(i)])
                qf, _ = _load_qs(qs_rs, w_rs, pk >> _PB, lane, g, zero_i32, False)
                return qf, []

            def ref_w(rb):
                wb = rb * _HEADS + g * 4
                return [
                    fx.Vector.from_elements(
                        [lds.wt[wb + hg * 16 + t] for t in range(4)], fx.Float32
                    )
                    for hg in range(_HG)
                ]

            # Wave `w` walks one run of `lst`.  The next page's keys are in
            # flight while it computes the current page's references, and each
            # reference's query while it computes the one before -- across page
            # boundaries too, since the reference after a bin's last is the
            # next bin's first.
            # Wave `w` walks the bins `[jb, je)`: the boundaries split the
            # cost `hp[k] + _PMA * k` (references, plus a per-page charge for
            # its key burst) into quarters, snapped to whole bins so no page
            # is loaded by two waves.  The run is references `[start, end)`
            # of the round's sorted list.
            tref = _uniform(lds.hp[_PMW])
            tcost = tref + _PMA * width
            t_lo = _uniform((wave * tcost) // _WAVES)
            t_hi = _uniform(((wave + 1) * tcost) // _WAVES)
            # jb, je: the first bin index k in [0, width] whose cost reaches
            # t_lo, t_hi respectively.
            jb = fx.Int32(-1)
            jl = fx.Int32(-1)
            step = 1
            while step * 2 <= _PMW:
                step *= 2
            while step >= 1:
                cb = jb + step
                cbc = (cb < width).select(cb, width)
                jb = ((cb <= width) & (lds.hp[cbc] + _PMA * cbc < t_lo)).select(cb, jb)
                cl_ = jl + step
                clc = (cl_ < width).select(cl_, width)
                jl = ((cl_ <= width) & (lds.hp[clc] + _PMA * clc < t_hi)).select(cl_, jl)
                step //= 2
            jb = _uniform(jb + 1)
            je = _uniform(jl + 1)
            start = _uniform(lds.hp[jb])
            end = _uniform(lds.hp[je])

            def page_live(jj):
                h0 = lds.hp[jj]
                h1 = lds.hp[jj + 1]
                lo_ = (h0 > start).select(h0, start)
                hi_ = (h1 < end).select(h1, end)
                return (jj < je) & (lo_ < hi_)

            kf0, ps0 = _issue_page(ictx, plo + jb, page_live(jb), _PMC)
            q0, w0 = ref_qw(start)
            for j, pst in range(jb, je, 1, init=list(kf0) + [ps0] + list(q0) + list(w0)):
                j = fx.Int32(j)
                kf = [fx.Vector(fx.as_ir_value(pst[t])) for t in range(4)]
                ps = fx.Float32(fx.as_ir_value(pst[4]))
                qa = [fx.Vector(fx.as_ir_value(pst[5 + t])) for t in range(_HG)]
                jn = j + 1
                kfn, psn = _issue_page(ictx, plo + jn, page_live(jn), _PMC)
                h0 = lds.hp[j]
                h1 = lds.hp[j + 1]
                rs0 = _uniform((h0 > start).select(h0, start))
                rs1 = _uniform((h1 < end).select(h1, end))
                _fence()
                for i in range(rs0, rs1, 1):
                    ii = fx.Int32(i)
                    qfrag = qa[:_HG]
                    qn, wn = ref_qw(ii + 1)
                    _fence()
                    pk = _uniform(lds.lst[ii])
                    rb = pk >> _PB
                    pos = pk & ((1 << _PB) - 1)
                    context = _readlane(cl_v, rb)
                    wfrag = ref_w(rb)
                    ctx = (
                        keys, OUT, qfrag, wfrag, lane, r, g, context,
                        max_seq, rb, zero_i32, unity, zero4,
                    )  # fmt: skip
                    _page_compute(ctx, kf, ps, pos)
                    qa = list(qn) + list(wn)
                yield list(kfn) + [psn] + list(qa)
            # Keep the warming loads: their values are otherwise dead.
            if _PMP:
                _llvm.inline_asm(
                    None,
                    [fx.as_ir_value(v) for v in warm],
                    "",
                    ",".join(["v"] * len(warm)),
                    has_side_effects=True,
                )

    # Pick the path and its grid in Python, outside anything traced.
    grid = (batch * split * nsl, 1, 1) if band else (split, batch, 1)
    if pmajor:
        grid = (split, 1, 1)

    if fused:
        fkern = fband_kernel if band_pipe else fband1_kernel
        order = None
        offsets = None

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
            fkern(Q, KV, WT, CL, BT, OUT).launch(
                grid=grid, block=(_THREADS, 1, 1), stream=stream
            )

    elif band:
        # Scratch for the warm-up compile only: the bucketed (page id,
        # position) words and the per-request band boundaries.
        order = torch.empty(ord_bytes, dtype=torch.uint8, device="cuda")
        offsets = torch.empty(off_bytes, dtype=torch.uint8, device="cuda")
        qshuf = torch.empty(q_bytes, dtype=torch.uint8, device="cuda")
        bkern = pmajor_kernel if pmajor else band_kernel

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
            QS: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),
        ):
            sort_kernel(Q, CL, BT, ORD, OFF, QS, KV).launch(
                grid=(batch + _NPF, 1, 1), block=(_THREADS, 1, 1), stream=stream
            )
            bkern(Q, KV, WT, CL, BT, OUT, ORD, OFF, QS).launch(
                grid=grid, block=(_THREADS, 1, 1), stream=stream
            )

    else:
        order = None
        offsets = None
        # Host-side pick, so batches 8 and up keep `logits_kernel` byte for byte.
        body = deep_kernel if deep else (small_kernel if small else logits_kernel)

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
    if band and not fused:
        args += [
            from_c_void_p(fx.Int8, order.data_ptr(), assumed_align=16),
            from_c_void_p(fx.Int8, offsets.data_ptr(), assumed_align=16),
            from_c_void_p(fx.Int8, qshuf.data_ptr(), assumed_align=16),
        ]
        tail = (ord_bytes, off_bytes, q_bytes)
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
    # Band mode's prepass scratch is this call's own: every word of it is
    # written by the sort kernel before the band kernel reads it.
    # One allocation for both buffers, held by `buf` until after the launch: a
    # tensor dropped right after `data_ptr()` hands its block to the next
    # allocation, so two separate temporaries could alias each other.
    scratch = ()
    if tail:
        ord_pad = -(-tail[0] // 256) * 256
        off_pad = -(-tail[1] // 256) * 256
        buf = torch.empty(ord_pad + off_pad + tail[2], dtype=torch.uint8, device=q.device)
        base = buf.data_ptr()
        scratch = (base, base + ord_pad, base + ord_pad + off_pad)
    launch(
        q.data_ptr(),
        kv_cache.data_ptr(),
        weights.data_ptr(),
        context_lens.data_ptr(),
        block_tables.data_ptr(),
        logits.data_ptr(),
        *scratch,
        torch.cuda.current_stream(q.get_device()).cuda_stream,
    )


def build_fp8_paged_mqa_logits_module():
    """Return this schema's entry point."""
    return run
