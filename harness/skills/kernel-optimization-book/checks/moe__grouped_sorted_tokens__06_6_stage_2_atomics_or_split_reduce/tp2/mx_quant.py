"""MXFP8 quant of the stage-1 input, once per token, and its e8m0 scales laid out per sorted row (FlyDSL).

Two launches. The first quantizes each token row to e4m3 under one power-of-two scale per 32 values (the least power
of two not below amax / 448) and keeps the row's scales in a per-token table. The second writes those scales to the
32-row tiled sorted-scale layout the GEMM reads: each sorted row takes its token's scales, and a padding row zeros.
One dword of that layout holds scales s and s + 4 of rows r and r + 16, so each thread writes whole dwords.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from .mx_types import MX_DEFAULT_ROUND_MODE as _DEFAULT_MODE
from .mx_types import MxDtypeInt as _D
from .quant_utils import emit_mx_e8m0_scale

BLOCK_THREADS = 256
VEC = 8  # bf16 per thread per pass: one 16-byte load


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def _bytes(p):
    return fx.inttoptr(
        fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=1),
        fx.Int64(fx.ptrtoint(p)),
    )


def _vec4(p, offset):
    """16 bytes at dword ``offset`` (a multiple of 4) as four i32."""
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((4, 268435456), (1, 4)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    fx.copy_atom_call(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def _scale_scatter_kernel(cols: int):
    """The kernel writing per-token e8m0 scales to the 32-row tiled sorted-scale layout, and its block size.

    A thread owns rows (rr, rr + 16) and scale group q of a tile: four whole dwords."""
    scale_cols = cols // 32
    tile_bytes = scale_cols * 32  # scale_cols is a multiple of 8: no column padding
    groups = scale_cols // 8
    items = 16 * groups  # (row pair, scale group) per 32-row tile
    tpb = -(-items // 64) * 64

    @flyc.kernel(known_block_size=[tpb, 1, 1])
    def mx_scale_scatter_kernel(
        token_scale: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        token_num: Int32,
    ):
        tile = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        num_valid = _p(num_valid_ids, fx.Int32)[0]
        ts = _p(token_scale, fx.Int32)
        if (tile * 32 < num_valid) & (tid < items):
            rr = tid & 15
            q = tid >> 4
            words = []
            for half in range_constexpr(2):  # rows r and r + 16
                row = tile * 32 + rr + half * 16
                packed = _p(sorted_ids, fx.Int32)[
                    (row < num_valid).select(row, fx.Int32(0))
                ]
                token = packed & 0xFFFFFF
                ok = (row < num_valid) & (token < token_num)
                base = (ok.select(token, fx.Int32(0)) * scale_cols + q * 8) >> 2
                lo = ok.select(ts[base], fx.Int32(0))
                hi = ok.select(ts[base + 1], fx.Int32(0))
                words.append((lo, hi))
            (a0, a1), (b0, b1) = words
            out = _p(out_scale_sorted, fx.Int32)
            for j in range_constexpr(4):
                sh = fx.Int32(8 * j)
                word = (
                    ((a0 >> sh) & 0xFF)
                    | (((b0 >> sh) & 0xFF) << fx.Int32(8))
                    | (((a1 >> sh) & 0xFF) << fx.Int32(16))
                    | (((b1 >> sh) & 0xFF) << fx.Int32(24))
                )
                out[(tile * tile_bytes + q * 256 + j * 64 + rr * 4) >> 2] = word

    return mx_scale_scatter_kernel, tpb


def build_mx_quant_module(cols: int):
    """A launcher quantizing ``cols``-wide bf16 token rows to MXFP8, with e8m0 scales in sorted-row order."""
    assert (
        cols % 256 == 0
    ), f"cols={cols} must be a multiple of 256 (whole dwords of the scale layout)"
    scale_cols = cols // 32
    passes = (cols + BLOCK_THREADS * VEC - 1) // (BLOCK_THREADS * VEC)

    @flyc.kernel
    def mx_token_quant_kernel(
        x: fx.Pointer, out_q: fx.Pointer, token_scale: fx.Pointer
    ):
        token = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        scale_i8 = _bytes(token_scale)
        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            in_cols = col0 < cols
            words = _vec4(
                x, token * (cols // 2) + in_cols.select(col0, fx.Int32(0)) // 2
            )
            v = words.bitcast(fx.BFloat16).extf(T.vec(VEC, T.f32))
            vals = [fx.Float32(v[i]) for i in range_constexpr(VEC)]
            amax = fx.Float32(0.0)
            for i in range_constexpr(VEC):
                amax = amax.maximumf(fx.math.absf(vals[i]))
            for dist in (1, 2):
                amax = amax.maximumf(amax.shuffle_xor(fx.Int32(dist), fx.Int32(64)))
            e8m0 = fx.Int32(
                emit_mx_e8m0_scale(
                    amax.ir_value(), mode=_DEFAULT_MODE, dtype=_D.FP8_E4M3
                )
            )
            inv_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            for w in range_constexpr(VEC // 4):
                lo = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        (vals[4 * w] * inv_scale).ir_value(),
                        (vals[4 * w + 1] * inv_scale).ir_value(),
                        fx.Int32(0).ir_value(),
                        0,
                    )
                )
                both = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        (vals[4 * w + 2] * inv_scale).ir_value(),
                        (vals[4 * w + 3] * inv_scale).ir_value(),
                        lo.ir_value(),
                        1,
                    )
                )
                if in_cols:
                    _p(out_q, fx.Int32)[token * (cols // 4) + col0 // 4 + w] = both
            if in_cols & ((col0 & 31) == 0):
                scale_i8[token * scale_cols + (col0 >> 5)] = e8m0.to(fx.Int8)

    mx_scale_scatter_kernel, scatter_threads = _scale_scatter_kernel(cols)

    @flyc.jit
    def launch_mx_quant(
        x: fx.Pointer,
        out_q: fx.Pointer,
        token_scale: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        token_num: fx.Int32,
        num_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        mx_token_quant_kernel(x, out_q, token_scale).launch(
            grid=(fx.Int64(token_num), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )
        mx_scale_scatter_kernel(
            token_scale, out_scale_sorted, sorted_ids, num_valid_ids, token_num
        ).launch(
            grid=(fx.Int64(num_tiles), 1, 1),
            block=(scatter_threads, 1, 1),
            stream=stream,
        )

    return launch_mx_quant


def build_zero_module():
    """A launcher zeroing ``n_dwords`` dwords, one dword per thread."""

    @flyc.kernel
    def zero_dwords_kernel(buf: fx.Pointer, n_dwords: Int32):
        i = fx.Int32(fx.gpu.block_idx.x) * BLOCK_THREADS + fx.Int32(fx.gpu.thread_idx.x)
        if i < n_dwords:
            _p(buf, fx.Int32)[i] = fx.Int32(0)

    @flyc.jit
    def launch_zero(
        buf: fx.Pointer, n_dwords: fx.Int32, n_blocks: fx.Int32, stream: fx.Stream
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        zero_dwords_kernel(buf, n_dwords).launch(
            grid=(fx.Int64(n_blocks), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_zero


SORT_THREADS = 1024
OWN_LDS_BYTES = 64 * 1024


def build_sort_quant_module(
    experts: int, topk: int, unit: int, tokens: int, cols: int, zero_dwords: int
):
    """The routing sort, MXFP8 token quant and zeroing of ``out`` for one token count: per-chunk histograms rank each
    route among its expert's routes in the chunk, then a scatter places it at its expert segment's start plus earlier
    chunks' routes plus its rank, so an expert's routes stay in token order."""
    from .moe_sorting_kernel import _allwave_inclusive_prefix_sum

    E = experts
    NT = SORT_THREADS
    assert E <= NT
    assert NT % topk == 0 and (topk & (topk - 1)) == 0
    CH = NT // topk  # tokens per histogram chunk
    assert CH % 4 == 0
    WPE = CH // 4  # mesh dwords per expert
    C = -(-tokens // CH)  # histogram chunks
    TPT = cols // VEC  # quant threads per token
    assert cols % VEC == 0 and TPT % 4 == 0 and TPT <= NT
    QT = NT // TPT  # tokens per quant block
    QB = -(-tokens // QT)
    ZB = -(-zero_dwords // (NT * 4))
    n_routes = tokens * topk
    scale_cols = cols // 32
    mesh_words = E * WPE
    e_passes = -(-E // NT)
    NW = NT // 64
    log2_topk = topk.bit_length() - 1

    @fx.struct
    class HistShared:
        mesh: fx.Array[fx.Int32, mesh_words, 16]

    @fx.struct
    class ScatterShared:
        base: fx.Array[fx.Int32, E, 16]
        seg_start: fx.Array[fx.Int32, E, 16]
        seg_count: fx.Array[fx.Int32, E, 16]
        scratch: fx.Array[fx.Int32, NW, 16]

    # the tail (block expert ids, padding sentinels): block b takes experts b, b + C, ..., ``unit`` threads each
    tail_experts = -(-E // C)
    tail_per_pass = NT // unit
    tail_passes = -(-tail_experts // tail_per_pass)
    blk_passes = -(-tokens // (unit * unit))
    assert NT % unit == 0

    # expert-owned scatter: block b owns EPB experts, places their routes and padding, then writes their rows' scales;
    # segments are padded to ``unit``, so no 32-row scale tile straddles two blocks. Few routes: more, smaller blocks
    EPB = 2 if n_routes <= 16384 else 4
    NB = -(-E // EPB)
    seg_cap = -(-tokens // unit) * unit  # most rows one expert can take
    map_cap = EPB * seg_cap
    groups = scale_cols // 8
    tile_items = 16 * groups
    tile_bytes = scale_cols * 32
    route_passes = -(-n_routes // NT)
    own_scatter = (
        E % EPB == 0
        and unit % 32 == 0
        and unit <= NT
        and 4 * (map_cap + C * EPB + 2 * EPB + NW) + 256 <= OWN_LDS_BYTES
    )

    def _lds(ptr, idx):
        return fx.ptr_load(ptr + fx.Int64(idx))

    def _lds_st(ptr, val, idx):
        fx.ptr_store(val, ptr + fx.Int64(idx))

    @flyc.kernel(known_block_size=[NT, 1, 1])
    def sort_hist_quant_kernel(
        topk_ids: fx.Pointer,
        x: fx.Pointer,
        out_q: fx.Pointer,
        token_scale: fx.Pointer,
        rank_out: fx.Pointer,
        hist: fx.Pointer,
        zero_buf: fx.Pointer,
    ):
        bid = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        mesh = fx.SharedAllocator().allocate(HistShared).peek().mesh.ptr
        mesh_b = fx.recast_iter(fx.Int8, mesh)
        ids = _p(topk_ids, fx.Int32)
        if bid < C:
            flat = bid * NT + tid
            valid = flat < n_routes
            e = ids[valid.select(flat, fx.Int32(0))]
            for i in range_constexpr(-(-mesh_words // NT)):
                w = tid + i * NT
                if w < mesh_words:
                    _lds_st(mesh, fx.Int32(0), w)
            fx.gpu.barrier()
            tl = tid >> log2_topk
            if valid:
                fx.ptr_store(fx.Int32(1).to(fx.Int8), mesh_b + fx.Int64(e * CH + tl))
            fx.gpu.barrier()
            q = tl >> 2
            low = (fx.Int32(1) << ((tl & 3) * 8)) - 1
            rank = fx.Int32(0)
            row = valid.select(e, fx.Int32(0)) * WPE
            for wi in range_constexpr(WPE):
                word = _lds(mesh, row + wi)
                m = (fx.Int32(wi) < q).select(
                    fx.Int32(-1), (fx.Int32(wi) == q).select(low, fx.Int32(0))
                )
                rank = rank + fx.Int32(fx.math.ctpop((word & m).ir_value()))
            if valid:
                if const_expr(own_scatter):
                    # the expert-owned scatter reads the route's expert and rank from one dword
                    _p(rank_out, fx.Int32)[flat] = (rank << 16) | e
                else:
                    _p(rank_out, fx.Int32)[flat] = rank
            for j in range_constexpr(e_passes):
                ee = tid + j * NT
                if ee < E:
                    cnt = fx.Int32(0)
                    for wi in range_constexpr(WPE):
                        cnt = cnt + fx.Int32(
                            fx.math.ctpop(_lds(mesh, ee * WPE + wi).ir_value())
                        )
                    _p(hist, fx.Int32)[bid * E + ee] = cnt
        if (bid >= C) & (bid < C + QB):
            sub = tid // TPT
            token = (bid - C) * QT + sub
            col0 = (tid - sub * TPT) * VEC
            ok = (token < tokens) & (sub < QT)
            safe_token = ok.select(token, fx.Int32(0))
            words = _vec4(
                x, safe_token * (cols // 2) + ok.select(col0, fx.Int32(0)) // 2
            )
            v = words.bitcast(fx.BFloat16).extf(T.vec(VEC, T.f32))
            vals = [fx.Float32(v[i]) for i in range_constexpr(VEC)]
            amax = fx.Float32(0.0)
            for i in range_constexpr(VEC):
                amax = amax.maximumf(fx.math.absf(vals[i]))
            for dist in (1, 2):
                amax = amax.maximumf(amax.shuffle_xor(fx.Int32(dist), fx.Int32(64)))
            e8m0 = fx.Int32(
                emit_mx_e8m0_scale(
                    amax.ir_value(), mode=_DEFAULT_MODE, dtype=_D.FP8_E4M3
                )
            )
            inv_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            for w in range_constexpr(VEC // 4):
                lo = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        (vals[4 * w] * inv_scale).ir_value(),
                        (vals[4 * w + 1] * inv_scale).ir_value(),
                        fx.Int32(0).ir_value(),
                        0,
                    )
                )
                both = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        (vals[4 * w + 2] * inv_scale).ir_value(),
                        (vals[4 * w + 3] * inv_scale).ir_value(),
                        lo.ir_value(),
                        1,
                    )
                )
                if ok:
                    _p(out_q, fx.Int32)[token * (cols // 4) + col0 // 4 + w] = both
            if ok & ((col0 & 31) == 0):
                _bytes(token_scale)[token * scale_cols + (col0 >> 5)] = e8m0.to(fx.Int8)
        if bid >= C + QB:
            zbase = (bid - C - QB) * (NT * 4) + tid
            for it in range_constexpr(4):
                zi = zbase + it * NT
                if zi < zero_dwords:
                    _p(zero_buf, fx.Int32)[zi] = fx.Int32(0)

    @flyc.kernel(known_block_size=[NT, 1, 1])
    def sort_scatter_kernel(
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        rank_in: fx.Pointer,
        hist: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_e: fx.Pointer,
        num_valid_ids: fx.Pointer,
    ):
        bid = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        lane = tid % 64
        wave = tid // 64
        lds = fx.SharedAllocator().allocate(ScatterShared).peek()
        base = lds.base.ptr
        scratch = lds.scratch.ptr
        h = _p(hist, fx.Int32)
        e_ok = tid < E
        safe_e = e_ok.select(tid, fx.Int32(0))
        flat = bid * NT + tid
        valid = flat < n_routes
        safe_flat = valid.select(flat, fx.Int32(0))
        e_r = _p(topk_ids, fx.Int32)[safe_flat]
        r = _p(rank_in, fx.Int32)[safe_flat]
        wt = _p(topk_weights, fx.Int32)[safe_flat]
        counts = [h[c * E + safe_e] for c in range_constexpr(C)]
        tot = fx.Int32(0)
        before = fx.Int32(0)
        for c in range_constexpr(C):
            tot = tot + counts[c]
            before = before + (fx.Int32(c) < bid).select(counts[c], fx.Int32(0))
        tot = e_ok.select(tot, fx.Int32(0))
        pad = (tot + (unit - 1)) // unit * unit
        _, incl = _allwave_inclusive_prefix_sum(pad, lane, wave, scratch, NW, 64)
        start = incl - pad
        total_padded = fx.Int32(0)
        for w in range_constexpr(NW):
            total_padded = total_padded + _lds(scratch, fx.Int32(w))
        if e_ok:
            _lds_st(base, start + before, tid)
            _lds_st(lds.seg_start.ptr, start, tid)
            _lds_st(lds.seg_count.ptr, tot, tid)
        fx.gpu.barrier()
        if valid:
            pos = _lds(base, e_r) + r
            _p(sorted_ids, fx.Int32)[pos] = ((flat & (topk - 1)) << 24) | (
                flat >> log2_topk
            )
            _p(sorted_w, fx.Int32)[pos] = wt
        slot = tid % unit
        for tp in range_constexpr(tail_passes):
            te = bid + (tid // unit + tp * tail_per_pass) * C
            if te < E:
                seg = _lds(lds.seg_start.ptr, te)
                cnt = _lds(lds.seg_count.ptr, te)
                padded_cnt = (cnt + (unit - 1)) // unit * unit
                if slot < padded_cnt - cnt:
                    _p(sorted_ids, fx.Int32)[seg + cnt + slot] = fx.Int32(
                        (topk << 24) | tokens
                    )
                    _p(sorted_w, fx.Int32)[seg + cnt + slot] = fx.Int32(0)
                for bp in range_constexpr(blk_passes):
                    blk = slot + bp * unit
                    if blk < padded_cnt // unit:
                        _p(sorted_e, fx.Int32)[seg // unit + blk] = te
        if (bid == 0) & (tid == 0):
            _p(num_valid_ids, fx.Int32)[0] = total_padded
            _p(num_valid_ids, fx.Int32)[1] = fx.Int32(tokens)

    @fx.struct
    class OwnShared:
        tokmap: fx.Array[fx.Int32, map_cap, 16]
        bef: fx.Array[fx.Int32, C * EPB, 16]
        own_start: fx.Array[fx.Int32, EPB, 16]
        own_count: fx.Array[fx.Int32, EPB, 16]
        scratch: fx.Array[fx.Int32, NW, 16]

    @flyc.kernel(known_block_size=[NT, 1, 1])
    def own_scatter_kernel(
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        rank_in: fx.Pointer,
        hist: fx.Pointer,
        token_scale: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_e: fx.Pointer,
        num_valid_ids: fx.Pointer,
    ):
        bid = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        lane = tid % 64
        wave = tid // 64
        lds = fx.SharedAllocator().allocate(OwnShared).peek()
        tokmap = lds.tokmap.ptr
        bef = lds.bef.ptr
        own_start = lds.own_start.ptr
        own_count = lds.own_count.ptr
        scratch = lds.scratch.ptr
        e0 = bid * EPB
        h = _p(hist, fx.Int32)
        e_ok = tid < E
        safe_e = e_ok.select(tid, fx.Int32(0))
        counts = [h[c * E + safe_e] for c in range_constexpr(C)]
        tot = fx.Int32(0)
        for c in range_constexpr(C):
            tot = tot + counts[c]
        tot = e_ok.select(tot, fx.Int32(0))
        pad = (tot + (unit - 1)) // unit * unit
        _, incl = _allwave_inclusive_prefix_sum(pad, lane, wave, scratch, NW, 64)
        start = incl - pad
        total_padded = fx.Int32(0)
        for w in range_constexpr(NW):
            total_padded = total_padded + _lds(scratch, fx.Int32(w))
        mine = e_ok & (tid >= e0) & (tid < e0 + EPB)
        if mine:
            l_own = tid - e0
            _lds_st(own_start, start, l_own)
            _lds_st(own_count, tot, l_own)
            run = fx.Int32(0)
            for c in range_constexpr(C):
                _lds_st(bef, run, fx.Int32(c * EPB) + l_own)
                run = run + counts[c]
        fx.gpu.barrier()
        row0 = _lds(own_start, fx.Int32(0))
        packed = _p(rank_in, fx.Int32)
        # every pass's (rank, expert) dword is loaded before the first branch, so the loads overlap
        v_all = [
            packed[
                (fx.Int32(j * NT) + tid < n_routes).select(
                    fx.Int32(j * NT) + tid, fx.Int32(0)
                )
            ]
            for j in range_constexpr(route_passes)
        ]
        for j in range_constexpr(route_passes):
            flat = j * NT + tid
            valid = flat < n_routes
            l_r = (v_all[j] & 0xFFFF) - e0
            if valid & (l_r >= 0) & (l_r < EPB):
                pos = (
                    _lds(own_start, l_r)
                    + _lds(bef, fx.Int32(j * EPB) + l_r)
                    + (v_all[j] >> 16)
                )
                _lds_st(tokmap, flat, pos - row0)
        row_end = row0
        for l in range_constexpr(EPB):
            seg = _lds(own_start, fx.Int32(l))
            cnt = _lds(own_count, fx.Int32(l))
            padded_cnt = (cnt + (unit - 1)) // unit * unit
            row_end = seg + padded_cnt
            if tid < padded_cnt - cnt:
                _lds_st(tokmap, fx.Int32(-1), seg + cnt + tid - row0)
            for bp in range_constexpr(blk_passes):
                blk = tid + bp * NT
                if blk < padded_cnt // unit:
                    _p(sorted_e, fx.Int32)[seg // unit + blk] = e0 + l
        fx.gpu.barrier()
        n_rows = row_end - row0
        tw = _p(topk_weights, fx.Int32)
        n_rit = (n_rows + (NT - 1)) // NT
        for it in range(n_rit):
            lr = fx.Int32(it) * NT + tid
            if lr < n_rows:
                m = _lds(tokmap, lr)
                real = m >= 0
                safe_m = real.select(m, fx.Int32(0))
                w = tw[safe_m]
                _p(sorted_ids, fx.Int32)[row0 + lr] = real.select(
                    ((safe_m & (topk - 1)) << 24) | (safe_m >> log2_topk),
                    fx.Int32((topk << 24) | tokens),
                )
                _p(sorted_w, fx.Int32)[row0 + lr] = real.select(w, fx.Int32(0))
        if (bid == 0) & (tid == 0):
            _p(num_valid_ids, fx.Int32)[0] = total_padded
            _p(num_valid_ids, fx.Int32)[1] = fx.Int32(tokens)
        fx.gpu.barrier()
        total_items = (row_end - row0) // 32 * tile_items
        ts = _p(token_scale, fx.Int32)
        outs = _p(out_scale_sorted, fx.Int32)
        n_it = (total_items + (NT - 1)) // NT
        for it in range(n_it):
            item = fx.Int32(it) * NT + tid
            if item < total_items:
                tile = item // tile_items
                rem = item - tile * tile_items
                rr = rem & 15
                q = rem >> 4
                lrow = tile * 32 + rr
                ma = _lds(tokmap, lrow)
                mb = _lds(tokmap, lrow + 16)
                oka = ma >= 0
                okb = mb >= 0
                ta = ma >> log2_topk
                tb = mb >> log2_topk
                ba = (oka.select(ta, fx.Int32(0)) * scale_cols + q * 8) >> 2
                bb = (okb.select(tb, fx.Int32(0)) * scale_cols + q * 8) >> 2
                a0 = oka.select(ts[ba], fx.Int32(0))
                a1 = oka.select(ts[ba + 1], fx.Int32(0))
                b0 = okb.select(ts[bb], fx.Int32(0))
                b1 = okb.select(ts[bb + 1], fx.Int32(0))
                gtile = (row0 >> 5) + tile
                for jj in range_constexpr(4):
                    sh = fx.Int32(8 * jj)
                    word = (
                        ((a0 >> sh) & 0xFF)
                        | (((b0 >> sh) & 0xFF) << fx.Int32(8))
                        | (((a1 >> sh) & 0xFF) << fx.Int32(16))
                        | (((b1 >> sh) & 0xFF) << fx.Int32(24))
                    )
                    outs[(gtile * tile_bytes + q * 256 + jj * 64 + rr * 4) >> 2] = word

    scale_scatter, scatter_threads = _scale_scatter_kernel(cols)

    @flyc.jit
    def launch_sort_quant(
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        x: fx.Pointer,
        out_q: fx.Pointer,
        token_scale: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        rank: fx.Pointer,
        hist: fx.Pointer,
        zero_buf: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_e: fx.Pointer,
        num_valid_ids: fx.Pointer,
        num_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        sort_hist_quant_kernel(
            topk_ids, x, out_q, token_scale, rank, hist, zero_buf
        ).launch(grid=(C + QB + ZB, 1, 1), block=(NT, 1, 1), stream=stream)
        if const_expr(own_scatter):
            own_scatter_kernel(
                topk_ids,
                topk_weights,
                rank,
                hist,
                token_scale,
                out_scale_sorted,
                sorted_ids,
                sorted_w,
                sorted_e,
                num_valid_ids,
            ).launch(grid=(NB, 1, 1), block=(NT, 1, 1), stream=stream)
        else:
            sort_scatter_kernel(
                topk_ids,
                topk_weights,
                rank,
                hist,
                sorted_ids,
                sorted_w,
                sorted_e,
                num_valid_ids,
            ).launch(grid=(C, 1, 1), block=(NT, 1, 1), stream=stream)
            scale_scatter(
                token_scale,
                out_scale_sorted,
                sorted_ids,
                num_valid_ids,
                fx.Int32(tokens),
            ).launch(
                grid=(fx.Int64(num_tiles), 1, 1),
                block=(scatter_threads, 1, 1),
                stream=stream,
            )

    return launch_sort_quant
