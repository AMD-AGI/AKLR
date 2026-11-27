"""Minimal FlyDSL loops of check_1.py / check_2.py: a runtime-trip loop of one buffer_load_dword and one add a
round, without and with a one-round register prefetch (E3's kernel), and the same loop with a bare-ptr_load
prologue/yield (the statement at line 68)."""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int32
from flydsl._mlir.extras import types as T
from aiter.ops.flydsl.kernels import buffer_ops


def make(kind, unroll=1, stride=64, vec=1):
    """kind: 'plain' (load then add each round) or 'prefetch' (round i adds the value loaded in round i-1 and
    issues round i+1's load before the add). Lane l of block b reads x[(b*n + i)*stride + l*vec ...]."""
    ukw = {} if unroll is None else {"unroll": unroll}

    def ld(rx, off):
        v = buffer_ops.buffer_load(rx, off, vec_width=vec, dtype=T.f32())
        return v

    if kind == "plain":
        @flyc.kernel
        def k_plain(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
            rx = buffer_ops.create_buffer_resource(x_ptr)
            ro = buffer_ops.create_buffer_resource(o_ptr)
            tid = fx.Int32(fx.thread_idx.x)
            base = fx.Int32(fx.block_idx.x) * n * fx.Int32(stride) + tid * fx.Int32(vec)
            acc = ld(rx, base) * 0.0
            for i, st in range(0, n, 1, init=[acc], **ukw):
                v = ld(rx, base + fx.Int32(i) * fx.Int32(stride))
                r = yield [st[0] + v]
            buffer_ops.buffer_store(r, ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(vec))
        return k_plain

    @flyc.kernel
    def k_prefetch(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
        rx = buffer_ops.create_buffer_resource(x_ptr)
        ro = buffer_ops.create_buffer_resource(o_ptr)
        tid = fx.Int32(fx.block_idx.x * 0) + fx.Int32(fx.thread_idx.x)
        base = fx.Int32(fx.block_idx.x) * n * fx.Int32(stride) + tid * fx.Int32(vec)
        first = ld(rx, base)
        acc = first * 0.0
        for i, st in range(0, n, 1, init=[acc, first], **ukw):
            # the next round's load first (clamped to the last round so no load runs past the block's rows)
            nxt_i = fx.Int32(i) + fx.Int32(1)
            nxt_i = (nxt_i < n).select(nxt_i, n - fx.Int32(1))
            nv = ld(rx, base + nxt_i * fx.Int32(stride))
            r = yield [st[0] + st[1], nv]
        buffer_ops.buffer_store(r[0], ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(vec))
    return k_prefetch


def launcher(kernel, grid, block):
    @flyc.jit
    def launch(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
        kernel(x_ptr, o_ptr, n).launch(grid=(grid, 1, 1), block=(block, 1, 1), stream=stream)
    return launch


def _gptr(addr_i64, vec=1):
    ptr_type = fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Global, 4 * vec)
    return fx.inttoptr(ptr_type, fx.Int64(addr_i64))


def make_ptr(kind, unroll=1, stride=64, vec=1):
    """The prefetch loop with fx.ptr_load from a raw global address (line 68). kind: 'bare' (init value and
    yielded value are both bare ptr_load results), 'select' (the prologue load passed through a .select on a
    loaded value that is never false: x[0] == x[0] for a finite x), 'plain' (no prefetch)."""
    ukw = {} if unroll is None else {"unroll": unroll}


    def at(x_addr, tid, i):
        row = fx.Int64(fx.Int32(fx.block_idx.x)) * fx.Int64(n_of[0]) + fx.Int64(i)
        off = (row * fx.Int64(stride) + fx.Int64(tid * fx.Int32(vec))) * fx.Int64(4)
        return fx.ptr_load(_gptr(x_addr + off, vec), fx.Float32 if vec == 1 else T.vector(vec, T.f32()))
    n_of = [None]

    if kind == "plain":
        @flyc.kernel
        def k_ptr_plain(x_addr: fx.Int64, o_ptr: fx.Tensor, n: Int32):
            ro = buffer_ops.create_buffer_resource(o_ptr)
            tid = fx.Int32(fx.thread_idx.x)
            n_of[0] = n
            acc = at(x_addr, tid, fx.Int32(0)) * 0.0
            for i, st in range(0, n, 1, init=[acc], **ukw):
                r = yield [st[0] + at(x_addr, tid, fx.Int32(i))]
            buffer_ops.buffer_store(r, ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(vec))
        return k_ptr_plain

    if kind == "bare":
        @flyc.kernel
        def k_ptr_bare(x_addr: fx.Int64, o_ptr: fx.Tensor, n: Int32):
            ro = buffer_ops.create_buffer_resource(o_ptr)
            tid = fx.Int32(fx.thread_idx.x)
            n_of[0] = n
            first = at(x_addr, tid, fx.Int32(0))
            acc = first * 0.0
            for i, st in range(0, n, 1, init=[acc, first], **ukw):
                nxt_i = fx.Int32(i) + fx.Int32(1)
                nxt_i = (nxt_i < n).select(nxt_i, n - fx.Int32(1))
                r = yield [st[0] + st[1], at(x_addr, tid, nxt_i)]
            buffer_ops.buffer_store(r[0], ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(vec))
        return k_ptr_bare

    if kind == "bare2":
        @flyc.kernel
        def k_ptr_bare2(x_addr: fx.Int64, o_ptr: fx.Tensor, n: Int32):
            # two rounds ahead: rounds i+1 and i+2 are in flight while round i is added
            ro = buffer_ops.create_buffer_resource(o_ptr)
            tid = fx.Int32(fx.thread_idx.x)
            n_of[0] = n
            first = at(x_addr, tid, fx.Int32(0))
            second = at(x_addr, tid, (fx.Int32(1) < n).select(fx.Int32(1), n - fx.Int32(1)))
            acc = first * 0.0
            for i, st in range(0, n, 1, init=[acc, first, second], **ukw):
                nxt_i = fx.Int32(i) + fx.Int32(2)
                nxt_i = (nxt_i < n).select(nxt_i, n - fx.Int32(1))
                r = yield [st[0] + st[1], st[2], at(x_addr, tid, nxt_i)]
            buffer_ops.buffer_store(r[0], ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(vec))
        return k_ptr_bare2

    @flyc.kernel
    def k_ptr_select(x_addr: fx.Int64, o_ptr: fx.Tensor, n: Int32):
        ro = buffer_ops.create_buffer_resource(o_ptr)
        tid = fx.Int32(fx.thread_idx.x)
        n_of[0] = n
        guard = fx.ptr_load(_gptr(x_addr))
        first = (guard == guard).select(at(x_addr, tid, fx.Int32(0)), at(x_addr, tid, fx.Int32(0)) * 0.0)
        acc = first * 0.0
        for i, st in range(0, n, 1, init=[acc, first], **ukw):
            nxt_i = fx.Int32(i) + fx.Int32(1)
            nxt_i = (nxt_i < n).select(nxt_i, n - fx.Int32(1))
            r = yield [st[0] + st[1], at(x_addr, tid, nxt_i)]
        buffer_ops.buffer_store(r[0], ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(vec))
    return k_ptr_select


def launcher_ptr(kernel, grid=1, block=64):
    @flyc.jit
    def launch(x_addr: fx.Int64, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
        kernel(x_addr, o_ptr, n).launch(grid=(grid, 1, 1), block=(block, 1, 1), stream=stream)
    return launch


def make_fat(live, attrs=None):
    """A kernel that keeps `live` dwordx4 values live at once (about 4*live VGPRs): all loaded first, then every
    one multiplied by every later one's first lane, summed. For register counts (lines 72 and 79)."""
    @flyc.kernel
    def k_fat(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
        rx = buffer_ops.create_buffer_resource(x_ptr)
        ro = buffer_ops.create_buffer_resource(o_ptr)
        tid = fx.Int32(fx.thread_idx.x)
        vals = []
        for j in range_constexpr(live):  # noqa: F821 - provided by the rewriter
            vals.append(buffer_ops.buffer_load(rx, (fx.Int32(j * 64) + tid) * fx.Int32(4), vec_width=4, dtype=T.f32()))
        acc = vals[0] * vals[live - 1]
        for j in range_constexpr(live):  # noqa: F821
            for k in range_constexpr(j + 1, live):  # noqa: F821
                acc = acc + vals[j] * vals[k]
        buffer_ops.buffer_store(acc, ro, tid * fx.Int32(4))
    return k_fat


def launcher_fat(kernel, attrs=None):
    @flyc.jit
    def launch(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
        k = kernel(x_ptr, o_ptr, n, value_attrs=attrs) if attrs is not None else kernel(x_ptr, o_ptr, n)
        k.launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return launch


def make_pad(pad, stride):
    """The load-then-add loop (dwordx4, no unroll) with `pad` dwordx4 values loaded before the loop and used only
    after it, so they stay live across it: the loop's VGPR count, hence the waves a SIMD can hold, grows with
    `pad` while the loop itself does not change (line 72). Lane l of block b reads x[(b*n + i)*stride + 4l]."""
    @flyc.kernel
    def k_pad(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
        rx = buffer_ops.create_buffer_resource(x_ptr)
        ro = buffer_ops.create_buffer_resource(o_ptr)
        tid = fx.Int32(fx.thread_idx.x)
        base = fx.Int32(fx.block_idx.x) * n * fx.Int32(stride) + tid * fx.Int32(4)
        pads = []
        for j in range_constexpr(pad):  # noqa: F821
            pads.append(buffer_ops.buffer_load(rx, tid * fx.Int32(4) + fx.Int32(j * 4 * 256 + 16), vec_width=4, dtype=T.f32()))  # one small block of x shared by every block: L2 hits
        acc = buffer_ops.buffer_load(rx, base, vec_width=4, dtype=T.f32()) * 0.0
        for i, st in range(0, n, 1, init=[acc], unroll=1):
            v = buffer_ops.buffer_load(rx, base + fx.Int32(i) * fx.Int32(stride), vec_width=4, dtype=T.f32())
            r = yield [st[0] + v]
        out = r
        for j in range_constexpr(pad):  # noqa: F821
            out = out + pads[j] * 0.0
        buffer_ops.buffer_store(out, ro, (fx.Int32(fx.block_idx.x) * fx.Int32(fx.block_dim.x) + tid) * fx.Int32(4))
    return k_pad
