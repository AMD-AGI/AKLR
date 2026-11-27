"""MXFP8 quant of the stage-1 input, once per token, and its e8m0 scales laid out per sorted row (FlyDSL).

Two launches. The first quantizes each token row to e4m3 under one power-of-two scale per 32 values (the least power
of two not below amax / 448) and keeps the row's scales in a per-token table. The second writes those scales to the
32-row tiled sorted-scale layout the GEMM reads: each sorted row takes its token's scales, and a padding row zeros.
One dword of that layout holds scales s and s + 4 of rows r and r + 16, so each thread writes whole dwords.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from .moe_sorting_kernel import _dpp_intra_wave_prefix_sum
from .mx_types import MX_DEFAULT_ROUND_MODE as _DEFAULT_MODE
from .mx_types import MxDtypeInt as _D
from .quant_utils import emit_mx_e8m0_scale

BLOCK_THREADS = 256
VEC = 8  # bf16 per thread per pass: one 16-byte load
LDS_SORT_MAX_TOKENS = 32  # one bit per token in each expert's i32 route mask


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


def _mxfp8_quant(words, shuffle_dists):
    """MXFP8 of this lane's bf16 ``words`` (16-byte vectors), its 32-value block spread over the lanes the xor
    ``shuffle_dists`` reach. Returns the block's e8m0 scale and the values as e4m3, four per i32."""
    vals = []
    for w in words:
        v = w.bitcast(fx.BFloat16).extf(T.vec(VEC, T.f32))
        vals += [fx.Float32(v[i]) for i in range_constexpr(VEC)]
    amax = fx.Float32(0.0)
    for i in range_constexpr(len(vals)):
        amax = amax.maximumf(fx.math.absf(vals[i]))
    for dist in shuffle_dists:
        amax = amax.maximumf(amax.shuffle_xor(fx.Int32(dist), fx.Int32(64)))
    e8m0 = fx.Int32(emit_mx_e8m0_scale(amax.ir_value(), mode=_DEFAULT_MODE, dtype=_D.FP8_E4M3))
    inv_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    q = []
    for w in range_constexpr(len(vals) // 4):
        lo = fx.Int32(
            rocdl.cvt_pk_fp8_f32(
                T.i32,
                (vals[4 * w] * inv_scale).ir_value(),
                (vals[4 * w + 1] * inv_scale).ir_value(),
                fx.Int32(0).ir_value(),
                0,
            )
        )
        q.append(
            fx.Int32(
                rocdl.cvt_pk_fp8_f32(
                    T.i32,
                    (vals[4 * w + 2] * inv_scale).ir_value(),
                    (vals[4 * w + 3] * inv_scale).ir_value(),
                    lo.ir_value(),
                    1,
                )
            )
        )
    return e8m0, q


def build_mx_quant_module(cols: int):
    """A launcher quantizing ``cols``-wide bf16 token rows to MXFP8, with e8m0 scales in sorted-row order."""
    assert cols % 256 == 0, f"cols={cols} must be a multiple of 256 (whole dwords of the scale layout)"
    scale_cols = cols // 32
    passes = (cols + BLOCK_THREADS * VEC - 1) // (BLOCK_THREADS * VEC)
    tile_bytes = scale_cols * 32  # scale_cols is a multiple of 8: no column padding
    pair_items = 16 * (scale_cols // 2)  # (row pair, scale pair) dwords per 32-row tile
    item_passes = (pair_items + BLOCK_THREADS - 1) // BLOCK_THREADS

    @flyc.kernel
    def mx_token_quant_kernel(x: fx.Pointer, out_q: fx.Pointer, token_scale: fx.Pointer):
        token = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        scale_i8 = _bytes(token_scale)
        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            in_cols = col0 < cols
            words = _vec4(x, token * (cols // 2) + in_cols.select(col0, fx.Int32(0)) // 2)
            v = words.bitcast(fx.BFloat16).extf(T.vec(VEC, T.f32))
            vals = [fx.Float32(v[i]) for i in range_constexpr(VEC)]
            amax = fx.Float32(0.0)
            for i in range_constexpr(VEC):
                amax = amax.maximumf(fx.math.absf(vals[i]))
            for dist in (1, 2):
                amax = amax.maximumf(amax.shuffle_xor(fx.Int32(dist), fx.Int32(64)))
            e8m0 = fx.Int32(emit_mx_e8m0_scale(amax.ir_value(), mode=_DEFAULT_MODE, dtype=_D.FP8_E4M3))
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

    @flyc.kernel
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
        scale_i8 = _bytes(token_scale)
        if tile * 32 < num_valid:
            for item_pass in range_constexpr(item_passes):
                item = tid + item_pass * BLOCK_THREADS
                if item < pair_items:
                    rr = item & 15
                    sp = item >> 4  # scale pair: s = 8 q + j and s + 4
                    q = sp >> 2
                    j = sp & 3
                    s = q * 8 + j
                    word = fx.Int32(0)
                    for half in range_constexpr(2):  # rows r and r + 16
                        row = tile * 32 + rr + half * 16
                        packed = _p(sorted_ids, fx.Int32)[(row < num_valid).select(row, fx.Int32(0))]
                        token = packed & 0xFFFFFF
                        ok = (row < num_valid) & (token < token_num)
                        base = ok.select(token, fx.Int32(0)) * scale_cols
                        lo = fx.Int32(scale_i8[base + s]) & 0xFF
                        hi = fx.Int32(scale_i8[base + s + 4]) & 0xFF
                        lo = ok.select(lo, fx.Int32(0))
                        hi = ok.select(hi, fx.Int32(0))
                        word = word | (lo << fx.Int32(8 * half)) | (hi << fx.Int32(16 + 8 * half))
                    _p(out_scale_sorted, fx.Int32)[(tile * tile_bytes + q * 256 + j * 64 + rr * 4) >> 2] = word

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
        mx_scale_scatter_kernel(token_scale, out_scale_sorted, sorted_ids, num_valid_ids, token_num).launch(
            grid=(fx.Int64(num_tiles), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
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
    def launch_zero(buf: fx.Pointer, n_dwords: fx.Int32, n_blocks: fx.Int32, stream: fx.Stream):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        zero_dwords_kernel(buf, n_dwords).launch(
            grid=(fx.Int64(n_blocks), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_zero


def build_moe_prelude_module(cols: int, n_experts: int, topk: int, tokens: int):
    """One launch for the sort, the token quant with scales at the sorted rows, and the zeroing of ``out``. Every
    workgroup builds the same token bitmask per expert in LDS, so all agree on the sorted order without a grid barrier;
    workgroup ``g`` quantizes token ``g``, writes its routes and zeroes out row ``g``, and owns blocks ``g (mod tokens)``."""
    assert cols % 256 == 0 and tokens <= LDS_SORT_MAX_TOKENS and topk <= 64
    E = n_experts
    scale_cols = cols // 32
    passes = (cols + BLOCK_THREADS * VEC - 1) // (BLOCK_THREADS * VEC)
    tile_bytes = scale_cols * 32
    pair_words = scale_cols // 2  # (scale, scale + 4) dword columns per row pair
    routes = tokens * topk
    route_passes = (routes + BLOCK_THREADS - 1) // BLOCK_THREADS
    e_per_thr = (E + BLOCK_THREADS - 1) // BLOCK_THREADS
    mask_passes = e_per_thr
    max_owned = topk  # ceil(blocks / tokens) <= ceil(tokens * topk / tokens)
    tok_items = topk * pair_words
    tok_passes = (tok_items + BLOCK_THREADS - 1) // BLOCK_THREADS
    pad_passes = (max_owned * 32 + BLOCK_THREADS - 1) // BLOCK_THREADS
    out_dwords = cols // 2  # bf16 row
    out_passes = (out_dwords + BLOCK_THREADS - 1) // BLOCK_THREADS
    n_waves = BLOCK_THREADS // 64
    sentinel = (topk << 24) | tokens

    @fx.struct
    class PreludeLds:
        mask: fx.Array[fx.Int32, E, 16]
        blk0: fx.Array[fx.Int32, E, 16]
        tscale: fx.Array[fx.Int32, scale_cols, 16]
        rows: fx.Array[fx.Int32, topk, 16]
        cnts: fx.Array[fx.Int32, topk, 16]
        own_e: fx.Array[fx.Int32, max_owned, 16]
        own_c: fx.Array[fx.Int32, max_owned, 16]
        scratch: fx.Array[fx.Int32, 8, 16]

    def ld(ptr, idx):
        return fx.Int32(fx.ptr_load(ptr + fx.Int64(idx)))

    def st(ptr, val, idx):
        fx.ptr_store(fx.Int32(val), ptr + fx.Int64(idx))

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def moe_prelude_kernel(
        x: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_w: fx.Pointer,
        out_q: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_eids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        out: fx.Pointer,
    ):
        g = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        lane = tid & 63
        wave = tid >> 6
        lds = fx.SharedAllocator().allocate(PreludeLds).peek()
        mask_p = lds.mask.ptr
        blk0_p = lds.blk0.ptr
        tscale_p = lds.tscale.ptr
        rows_p = lds.rows.ptr
        cnts_p = lds.cnts.ptr
        own_e_p = lds.own_e.ptr
        own_c_p = lds.own_c.ptr
        scratch_p = lds.scratch.ptr
        ids_i32 = _p(topk_ids, fx.Int32)
        w_i32 = _p(topk_w, fx.Int32)
        sids_i32 = _p(sorted_ids, fx.Int32)
        sw_i32 = _p(sorted_w, fx.Int32)
        sc_i32 = _p(out_scale_sorted, fx.Int32)
        sc_i8 = _bytes(out_scale_sorted)

        # every global load at entry: none of them waits behind a store or a barrier
        hid = []
        okr = []
        for i in range_constexpr(route_passes):
            r = tid + i * BLOCK_THREADS
            ok = r < routes
            hid.append(ids_i32[ok.select(r, fx.Int32(0))])
            okr.append(ok)
        ro = g * topk + (tid < topk).select(tid, fx.Int32(0))
        own_id = ids_i32[ro]
        own_w = w_i32[ro]
        xwords = []
        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            in_cols = col0 < cols
            xwords.append(_vec4(x, g * (cols // 2) + in_cols.select(col0, fx.Int32(0)) // 2))

        for i in range_constexpr(mask_passes):
            e = tid + i * BLOCK_THREADS
            if e < E:
                st(mask_p, 0, e)
        fx.gpu.barrier()

        # the bitmask is an OR, so the order the routes arrive in does not matter
        for i in range_constexpr(route_passes):
            r = tid + i * BLOCK_THREADS
            if okr[i]:
                t = r // topk
                llvm.AtomicRMWOp(
                    llvm.AtomicBinOp._or,
                    fx.to_llvm_ptr(mask_p + fx.Int64(hid[i])),
                    (fx.Int32(1) << t).ir_value(),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="workgroup",
                )
        # token g's e4m3 stays in registers until the stores; its e8m0 scales go to LDS
        qwords = []
        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            in_cols = col0 < cols
            e8m0, q = _mxfp8_quant([xwords[pass_idx]], (1, 2))
            qwords += q
            if in_cols & ((col0 & 31) == 0):
                st(tscale_p, e8m0 & 0xFF, col0 >> 5)
        fx.gpu.barrier()

        cnts = []
        blks = []
        local = fx.Int32(0)
        for c in range_constexpr(e_per_thr):
            e = tid * e_per_thr + c
            ok = e < E
            m = ok.select(ld(mask_p, ok.select(e, fx.Int32(0))), fx.Int32(0))
            cnt = fx.Int32(fx.math.ctpop(m))
            nb = (cnt + 31) >> 5
            cnts.append(cnt)
            blks.append(nb)
            local = local + nb
        incl = fx.Int32(_dpp_intra_wave_prefix_sum(local, lane, 64))
        if lane == 63:
            st(scratch_p, incl, wave)
        fx.gpu.barrier()
        cross = fx.Int32(0)
        total = fx.Int32(0)
        for w in range_constexpr(n_waves):
            wt = ld(scratch_p, w)
            cross = (wave > w).select(cross + wt, cross)
            total = total + wt
        run_blk = incl + cross - local
        for c in range_constexpr(e_per_thr):
            e = tid * e_per_thr + c
            ok = e < E
            if ok:
                st(blk0_p, run_blk, e)
            if ok & (blks[c] > 0) & ((run_blk % tokens) == g):
                st(own_e_p, e, run_blk // tokens)
                st(own_c_p, cnts[c], run_blk // tokens)
            run_blk = run_blk + blks[c]
        fx.gpu.barrier()

        # token g's sorted rows go to LDS only: the global stores come after the last barrier
        own_m = ld(mask_p, own_id)
        own_row = ld(blk0_p, own_id) * 32 + fx.Int32(fx.math.ctpop(own_m & ((fx.Int32(1) << g) - 1)))
        if tid < topk:
            st(rows_p, own_row, tid)
            st(cnts_p, fx.Int32(fx.math.ctpop(own_m)), tid)
        fx.gpu.barrier()

        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            if col0 < cols:
                for w in range_constexpr(VEC // 4):
                    _p(out_q, fx.Int32)[g * (cols // 4) + col0 // 4 + w] = qwords[pass_idx * (VEC // 4) + w]
        if (g == 0) & (tid == 0):
            _p(num_valid_ids, fx.Int32)[0] = total * 32
            _p(num_valid_ids, fx.Int32)[1] = fx.Int32(tokens)
        if tid < topk:
            sids_i32[own_row] = (tid << 24) | g
            sw_i32[own_row] = own_w

        # a scale dword holds scales s and s + 4 of rows rr and rr + 16
        for i in range_constexpr(tok_passes):
            item = tid + i * BLOCK_THREADS
            if item < tok_items:
                k = item // pair_words
                dq = item % pair_words
                q = dq >> 2
                j = dq & 3
                s = q * 8 + j
                row = ld(rows_p, k)
                cnt = ld(cnts_p, k)
                rt = row & 31
                rr = rt & 15
                half = rt >> 4
                lo = ld(tscale_p, s)
                hi = ld(tscale_p, s + 4)
                addr = (row >> 5) * tile_bytes + q * 256 + j * 64 + rr * 4
                shared = (half == 1) | ((rt + 16) < cnt)
                if shared:
                    sc_i8[addr + half] = lo.to(fx.Int8)
                    sc_i8[addr + 2 + half] = hi.to(fx.Int8)
                else:
                    sc_i32[addr >> 2] = lo | (hi << 16)

        # padding rows' scales are left unwritten: both stages drop sentinel rows, and a GEMM row reads only its own
        n_owned = (total > g).select((total - g + (tokens - 1)) // tokens, fx.Int32(0))
        if tid < n_owned:
            _p(sorted_eids, fx.Int32)[g + tid * tokens] = ld(own_e_p, tid)
        for i in range_constexpr(pad_passes):
            item = tid + i * BLOCK_THREADS
            o = item >> 5
            rt = item & 31
            if o < n_owned:
                row = (g + o * tokens) * 32 + rt
                if rt >= ld(own_c_p, o):
                    sids_i32[row] = fx.Int32(sentinel)
                    sw_i32[row] = fx.Int32(0)
        out_i32 = _p(out, fx.Int32)
        for i in range_constexpr(out_passes):
            d = tid + i * BLOCK_THREADS
            if d < out_dwords:
                out_i32[g * out_dwords + d] = fx.Int32(0)

    @flyc.jit
    def launch_moe_prelude(
        x: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_w: fx.Pointer,
        out_q: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_eids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        out: fx.Pointer,
        stream: fx.Stream,
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        moe_prelude_kernel(
            x, topk_ids, topk_w, out_q, out_scale_sorted, sorted_ids, sorted_w, sorted_eids, num_valid_ids, out
        ).launch(grid=(tokens, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return launch_moe_prelude
