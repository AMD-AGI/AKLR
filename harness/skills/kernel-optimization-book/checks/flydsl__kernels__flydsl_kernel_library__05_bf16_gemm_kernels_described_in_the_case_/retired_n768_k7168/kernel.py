"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T for small m, without atomics.
Smallest m: one workgroup per output tile, K split across its waves. Larger m: K is also
split across workgroups; reducers in the same launch sum the splits in fixed order."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 768
_K = 7168
_XCDS = 8

# m upper bound -> (MFMA tile edge, builder arguments); the edge picks the builder.
_CONFIGS = types.MappingProxyType(
    {
        8: (4, 8, 2, 3, 7),
        16: (16, 1, 3, 7, 16, 7),
        32: (16, 2, 3, 7, 16, 7),
        48: (16, 3, 3, 7, 16, 7),
        64: (16, 4, 3, 7, 16, 7),
        80: (16, 5, 3, 7, 16, 7),
        96: (16, 6, 3, 7, 16, 7),
        1 << 30: (16, 7, 3, 7, 16, 7),
    }
)

_MAGIC = 0x5A17C0DE
_SPLIT_TAG = 1 << 16
_SC01 = 17  # sc0 | sc1: device-coherent access that bypasses the non-coherent caches
# Far above a normal wait: a reducer not released by then writes NaN, so it terminates.
_MAX_POLLS = 1 << 16
_LDS_PAD_BYTES = 84 * 1024
_LDS_PAD_MAX_MA = 3


def _as_i32(v):
    if isinstance(v, int):
        return fx.arith.constant(v)
    v = fx.arith.unwrap(v)
    t = v.type
    if isinstance(t, ir.IntegerType):
        if t.width == 32:
            return v
        if t.width > 32:
            return std_arith.TruncIOp(T.i32, v).result
        return std_arith.ExtSIOp(T.i32, v).result
    return std_arith.IndexCastOp(T.i32, v).result


def _rsrc(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _byte_off(elem_off, elem_ty):
    return std_arith.MulIOp(
        _as_i32(elem_off), fx.arith.constant(elem_ty.width // 8)
    ).result


def _bload(res_ty, rsrc, elem_off, aux=0):
    off = _byte_off(elem_off, res_ty.element_type)
    return rocdl_d.RawPtrBufferLoadOp(
        res_ty, rsrc, off, fx.arith.constant(0), aux=_aux(aux)
    ).result


def _bstore(data, rsrc, elem_off, aux=0):
    data = fx.arith.unwrap(data)
    dt = data.type
    off = _byte_off(elem_off, dt.element_type if hasattr(dt, "element_type") else dt)
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=_aux(aux))


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


@functools.cache
def _launcher(m):
    cfg = _CONFIGS[min(bound for bound in _CONFIGS if m <= bound)]
    if cfg[0] == 16:
        return _build16(m, *cfg[1:])
    return _build4(m, *cfg[1:]), 0


def _count_ready_line(rsrc, flag_base, t, splits):
    """Count the set flags of sub-tile t, which share one cache line. Split sp is set
    when its flag holds MAGIC ^ sp * SPLIT_TAG ^ t: unique to that site, so a stale word
    from another site never matches."""
    line = flag_base + t * splits
    loads = [_bload(T.i32x4, rsrc, line + q * 4, _SC01) for q in range(splits // 4)]
    magic_t = std_arith.XOrIOp(fx.arith.constant(_MAGIC), _as_i32(t)).result
    cnt = None
    for sp in range(splits):
        v = _as_i32(Vector(loads[sp // 4])[sp % 4])
        want = std_arith.XOrIOp(magic_t, fx.arith.constant(sp * _SPLIT_TAG)).result
        eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, v, want).result
        c = std_arith.ExtUIOp(T.i32, eq).result
        cnt = c if cnt is None else std_arith.AddIOp(cnt, c).result
    return cnt


def _build16(m, ma, ns, waves, splits, window):
    """Split-K in one launch: the first `grid` workgroups write fp32 partials, then a
    flag per sub-tile. Later workgroups, dispatched once every producer is, give `red_k`
    waves a sub-tile each: await its flags, sum splits in order, store, clear flags."""
    n, k = _N, _K
    bm = 16 * ma
    bn = 16 * ns
    n_tiles = n // bn
    assert m <= bm
    grid = n_tiles * splits
    kpart = k // splits
    kslice = kpart // waves
    atoms = kslice // 32
    assert atoms * 32 * waves * splits == k
    assert splits % _XCDS == 0 and grid % _XCDS == 0
    depth = min(window, atoms)
    threads = waves * 64
    groups = ma * ns
    tasks = groups * 64
    n16 = n // 16
    sub = ma * n16
    part_numel = splits * sub * 256
    flag_base = part_numel
    ws_numel = part_numel + splits * sub
    red_k = 2
    red_wgs = (sub + red_k - 1) // red_k
    total_grid = grid + red_wgs

    lds_numel = waves * groups * 256
    if ma <= _LDS_PAD_MAX_MA:
        # Over half a CU's LDS, so a reducer never shares a CU with a producer: reducers
        # start as producers retire instead of polling beside them.
        lds_numel = max(lds_numel, _LDS_PAD_BYTES // 4)
    Partials = fx.Array[fx.Float32, lds_numel, 16]

    @flyc.kernel
    def gemm_n768_k7168_mfma16(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        w_rsrc = _rsrc(W, ws_numel * 4)
        c_rsrc = _rsrc(C, m * n * 2)
        if bid < fx.Int32(grid):
            # Workgroups round-robin over the XCDs: each XCD gets a contiguous range of
            # K splits, so its L2 holds only that K slice of A and B.
            xcd_id = bid % _XCDS
            local = bid // _XCDS
            n_tile = local % n_tiles
            s = xcd_id * (splits // _XCDS) + local // n_tiles
            r = lane % 16
            kq = lane // 16
            a_rsrc = _rsrc(A, m * k * 2)
            b_rsrc = _rsrc(B, n * k * 2)
            kbase = s * kpart + wave * kslice + kq * 8
            a_off = [(i * 16 + r) * k + kbase for i in range(ma)]
            b_off = [(n_tile * bn + j * 16 + r) * k + kbase for j in range(ns)]

            def load(s_idx):
                bv = [
                    _bload(T.bf16x8, b_rsrc, b_off[j] + s_idx * 32) for j in range(ns)
                ]
                av = [
                    _bload(T.bf16x8, a_rsrc, a_off[i] + s_idx * 32) for i in range(ma)
                ]
                return av, bv

            blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
            acc = [
                fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(groups)
            ]
            win = [load(j) for j in range(depth)]
            for s_idx in range_constexpr(atoms):
                av, bv = win[0]
                if const_expr(s_idx + depth < atoms):
                    win = win[1:] + [load(s_idx + depth)]
                else:
                    win = win[1:]
                for i in range_constexpr(ma):
                    for j in range_constexpr(ns):
                        acc[i * ns + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                            T.f32x4, av[i], bv[j], acc[i * ns + j], 0, 0, blgp
                        ).res

            vec4f = fx.Vector.make_type(4, fx.Float32)
            smem = fx.SharedAllocator()
            part = smem.allocate(Partials).peek().ptr
            for g in range_constexpr(groups):
                fx.ptr_store(
                    Vector(acc[g]), part + (wave * groups + g) * 256 + lane * 4
                )
            fx.gpu.barrier()
            for it in range_constexpr((tasks + threads - 1) // threads):
                task = tid + it * threads
                if task < fx.Int32(tasks):
                    total = fx.ptr_load(part + task * 4, result_type=vec4f)
                    for w in range_constexpr(1, waves):
                        total = total + fx.ptr_load(
                            part + w * groups * 256 + task * 4, result_type=vec4f
                        )
                    g = task // 64
                    t = (g // ns) * n16 + n_tile * ns + g % ns
                    _bstore(total, w_rsrc, ((s * sub + t) * 64 + task % 64) * 4, _SC01)
            # Coherent partial stores must finish before the barrier ahead of the flags.
            rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tid < fx.Int32(groups):
                tf = (tid // ns) * n16 + n_tile * ns + tid % ns
                tag = std_arith.XOrIOp(
                    fx.arith.constant(_MAGIC), _as_i32(s * _SPLIT_TAG + tf)
                ).result
                _bstore(tag, w_rsrc, flag_base + tf * splits + s, _SC01)
        else:
            # Waves >= red_k get t >= sub and skip the reduction below.
            t = (bid - grid) * red_k + wave + (wave // red_k) * sub
            if t < fx.Int32(sub):
                nready = fx.Int32(_count_ready_line(w_rsrc, flag_base, t, splits))
                polls = fx.Int32(0)
                while (nready != fx.Int32(splits)) & (polls < fx.Int32(_MAX_POLLS)):
                    # The sleep also keeps the flag loads inside the loop, which is
                    # otherwise folded away so that reducers time out.
                    rocdl_d.s_sleep(1)
                    nready = fx.Int32(_count_ready_line(w_rsrc, flag_base, t, splits))
                    polls = polls + fx.Int32(1)
                # No acquire fence (an L2 invalidate): these loads are coherent too.
                idx = t * 64 + lane
                total = Vector(_bload(T.f32x4, w_rsrc, idx * 4, _SC01))
                for sp in range_constexpr(1, splits):
                    total = total + Vector(
                        _bload(T.f32x4, w_rsrc, (sp * sub * 64 + idx) * 4, _SC01)
                    )
                ready = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq,
                    _as_i32(nready),
                    fx.arith.constant(splits),
                ).result
                nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
                total = Vector(
                    std_arith.SelectOp(ready, fx.arith.unwrap(total), nan4).result
                )
                cast = total.to(fx.BFloat16)
                row = (t // n16) * 16 + (lane // 16) * 4
                col = (t % n16) * 16 + lane % 16
                for e in range_constexpr(4):
                    _bstore(cast[e], c_rsrc, (row + e) * n + col)
                if lane < fx.Int32(splits):
                    _bstore(0, w_rsrc, flag_base + t * splits + lane)

    @flyc.jit
    def launch(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream
    ):
        gemm_n768_k7168_mfma16(A, B, C, W).launch(
            grid=(total_grid, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch, ws_numel


def _build4(m, waves, ga, bn, window):
    """`ga` row blocks of the narrowest MFMA by a `bn`-wide column block, K split
    across the waves. MFMA columns at or past `bn` load row n, past the buffer, so they
    read zero and are never stored."""
    n, k = _N, _K
    bm = 4 * ga
    assert bn <= 4 and n % bn == 0
    n_tiles = n // bn
    assert n_tiles % _XCDS == 0
    m_tiles = (m + bm - 1) // bm
    grid = n_tiles * m_tiles
    nchunks = k // 128
    assert nchunks % waves == 0
    per_wave = nchunks // waves
    depth = min(window, per_wave)
    threads = waves * 64
    s2_tasks = ga * 64
    s3_tasks = ga * 4
    assert s3_tasks <= threads

    Partials = fx.Array[fx.Float32, waves * ga * 256, 16]

    @flyc.kernel
    def gemm_n768_k7168_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        vec4f = fx.Vector.make_type(4, fx.Float32)
        i16x8 = ir.VectorType.get([8], T.i16)
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        xcd_id = bid % _XCDS
        local = bid // _XCDS
        n_tile = xcd_id * (n_tiles // _XCDS) + local // m_tiles
        m_tile = local % m_tiles
        r = lane % 4
        blk = lane // 4
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        kbase = wave * 128 + blk * 8
        a_off = [(m_tile * bm + i * 4 + r) * k + kbase for i in range(ga)]
        b_row = n_tile * bn + r + (r // bn) * (n - n_tile * bn - r)
        b_off = b_row * k + kbase

        def split(v):
            x = Vector(std_arith.BitcastOp(i16x8, v).result)
            lo = fx.arith.unwrap(x.shuffle(x, [0, 1, 2, 3]))
            hi = fx.arith.unwrap(x.shuffle(x, [4, 5, 6, 7]))
            return lo, hi

        def load(s_idx):
            step = s_idx * waves * 128
            av = [_bload(T.bf16x8, a_rsrc, a_off[i] + step) for i in range(ga)]
            return av, _bload(T.bf16x8, b_rsrc, b_off + step)

        blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(ga)]
        win = [load(j) for j in range(depth)]
        for s_idx in range_constexpr(per_wave):
            av, bv = win[0]
            if const_expr(s_idx + depth < per_wave):
                win = win[1:] + [load(s_idx + depth)]
            else:
                win = win[1:]
            asp = [split(v) for v in av]
            bsp = split(bv)
            for h in range_constexpr(2):
                for i in range_constexpr(ga):
                    acc[i] = rocdl_d.mfma_f32_4x4x4bf16_1k(
                        T.f32x4, asp[i][h], bsp[h], acc[i], 0, 0, blgp
                    ).res

        smem = fx.SharedAllocator()
        part = smem.allocate(Partials).peek().ptr
        for g in range_constexpr(ga):
            fx.ptr_store(Vector(acc[g]), part + (wave * ga + g) * 256 + lane * 4)
        fx.gpu.barrier()
        # Sum over waves in index order; the result overwrites wave 0's slot.
        for it in range_constexpr((s2_tasks + threads - 1) // threads):
            task = tid + it * threads
            if task < fx.Int32(s2_tasks):
                total = fx.ptr_load(part + task * 4, result_type=vec4f)
                for w in range_constexpr(1, waves):
                    total = total + fx.ptr_load(
                        part + w * ga * 256 + task * 4, result_type=vec4f
                    )
                fx.ptr_store(total, part + task * 4)
        fx.gpu.barrier()
        # Sum over the MFMA's K blocks in index order and store.
        if tid < fx.Int32(s3_tasks):
            g = tid // 4
            j = tid % 4
            total = fx.ptr_load(part + g * 256 + j * 4, result_type=vec4f)
            for b in range_constexpr(1, 16):
                total = total + fx.ptr_load(
                    part + g * 256 + (b * 4 + j) * 4, result_type=vec4f
                )
            cast = total.to(fx.BFloat16)
            base = (m_tile * bm + g * 4) * n + n_tile * bn + j
            if j < fx.Int32(bn):
                for e in range_constexpr(4):
                    _bstore(cast[e], c_rsrc, base + e * n)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n768_k7168_kernel(A, B, C).launch(
            grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n768_k7168 expects trans_b=True and no bias")
    launch, ws_numel = _launcher(a.shape[0])
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    if ws_numel:
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
        launch(a, b, out, ws, stream=stream)
    else:
        launch(a, b, out, stream=stream)
