"""FlyDSL bf16 GEMM out = a @ b^T, one launch per call: each workgroup splits K over its
waves and sums their partials in LDS in a fixed order, so results are reproducible."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler import from_c_void_p
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

_N = 163840
_K = 256
_ELEM_BYTES = 2  # bf16
_XCDS = 8
_GROUP = 8  # adjacent column tiles per XCD: neighbouring tiles finish C rows in one L2
_PRELOAD_DWORDS = 3 * 2  # C, A, B pointers in SGPRs skip the kernarg load
_CONFIGS = types.MappingProxyType(  # largest m -> _build_skinny(waves, ns, halves, ...)
    {
        1: (4, 1, 1, True, False),
        3: (8, 2, 1, True, True),
        16: (4, 1, 2, False, True),
    }
)


def _rsrc(ptr, nbytes):
    """Buffer resource whose accesses past nbytes read 0 and drop stores."""
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, nbytes))


def _bload(rsrc, elem_off):
    return rocdl.raw_ptr_buffer_load(T.bf16x8, rsrc, elem_off * _ELEM_BYTES, 0)


def _bload_b(rsrc, elem_off):
    return rocdl.raw_ptr_buffer_load(T.bf16x8, rsrc, elem_off * _ELEM_BYTES, 0, aux=2)


def _bstore(data, rsrc, elem_off):
    rocdl.raw_ptr_buffer_store(
        fx.arith.unwrap(data),
        rsrc,
        (elem_off * _ELEM_BYTES).ir_value(),
        fx.Int32(0).ir_value(),
    )


def _grouped_tile(n_tiles):
    """Column tile of this workgroup: blocks are dealt to the XCDs round robin."""
    span = _XCDS * _GROUP
    assert n_tiles % span == 0
    bid = fx.block_idx.x
    return (bid // span) * span + (bid % _XCDS) * _GROUP + (bid // _XCDS) % _GROUP


def _ptr(tensor):
    return from_c_void_p(fx.BFloat16, tensor.data_ptr(), assumed_align=16)


@functools.cache
def _launcher(m, device):
    launch = _build_skinny(m, *_CONFIGS[min(bound for bound in _CONFIGS if m <= bound)])
    c_ex = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    compiled = flyc.compile[
        {"llvm_options": {"amdgpu-kernarg-preload-count": _PRELOAD_DWORDS}}
    ](
        launch,
        _ptr(c_ex),
        _ptr(a_ex),
        _ptr(b_ex),
        fx.Stream(torch.cuda.current_stream(device)),
    )

    def call(a, b, out):
        compiled(
            _ptr(out), _ptr(a), _ptr(b), fx.Stream(torch.cuda.current_stream(a.device))
        )

    return call


def _build_skinny(m, waves, ns, halves, a_direct, packed):
    """One MFMA row block by ns*halves column groups per workgroup; wave w owns K slice
    w % waves of column half w // waves, with A in LDS or (a_direct) in VGPRs. MFMA runs
    as C^T = B A^T so a lane's four results are consecutive columns of one row."""
    assert m <= 16
    n, k = _N, _K
    bn = 16 * ns * halves
    n_tiles = n // bn
    kslice = k // waves
    steps = kslice // 32
    assert steps * 32 * waves == k
    threads = waves * halves * 64
    A_STRIDE = k + 8  # bf16 elements per staged A row: the pad spreads rows over banks
    a_vecs = 16 * (k // 8)
    slot = 64 * 4  # floats of one 16-column group's partials
    wave_part = ns * slot
    part_floats = waves * halves * wave_part
    if not a_direct:
        assert a_vecs % threads == 0
        part_floats = max(part_floats, 16 * A_STRIDE // 2)
    Partials = fx.Array[fx.Float32, part_floats, 16]
    assert packed or halves == 1

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_n163840_k256_skinny(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        r = lane % 16
        kq = lane // 16
        a_rsrc = _rsrc(A, m * k * _ELEM_BYTES)
        b_rsrc = _rsrc(B, n * k * _ELEM_BYTES)
        c_rsrc = _rsrc(C, m * n * _ELEM_BYTES)
        if const_expr(halves == 1):
            s_idx = wave
            h_idx = 0
        else:
            s_idx = wave % waves
            h_idx = wave // waves
        kbase = s_idx * kslice + kq * 8
        if const_expr(a_direct):  # rows >= m read 0 through A's num_records
            av = [_bload(a_rsrc, r * k + kbase + t * 32) for t in range(steps)]
        n_tile = _grouped_tile(n_tiles)
        b_off = [
            (n_tile * bn + h_idx * (16 * ns) + j * 16 + r) * k + kbase
            for j in range(ns)
        ]
        part = fx.SharedAllocator().allocate(Partials).peek().ptr
        a_lds = fx.recast_iter(fx.BFloat16, part)

        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(ns)]
        bv = [  # B loads go out first so their latency overlaps the A staging
            [_bload_b(b_rsrc, b_off[j] + t * 32) for j in range(ns)] for t in range(steps)
        ]
        if const_expr(not a_direct):
            items = []
            for it in range_constexpr(a_vecs // threads):
                v = tid + it * threads
                items.append((v // (k // 8), v % (k // 8)))
            vals = [_bload(a_rsrc, arow * k + ac8 * 8) for arow, ac8 in items]
            for (arow, ac8), val in zip(items, vals):
                fx.ptr_store(val, a_lds + arow * A_STRIDE + ac8 * 8)
            fx.gpu.barrier()
        for t in range_constexpr(steps):
            if const_expr(a_direct):
                a_t = av[t]
            else:
                a_t = fx.ptr_load(
                    a_lds + r * A_STRIDE + kbase + t * 32, result_type=T.bf16x8
                )
            for j in range_constexpr(ns):
                acc[j] = rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [bv[t][j], a_t, acc[j]])

        vec4f = fx.Vector.make_type(4, fx.Float32)
        if const_expr(not a_direct):
            fx.gpu.barrier()  # the partials overwrite the staged A
        for j in range_constexpr(ns):
            fx.ptr_store(fx.Vector(acc[j]), part + (wave * ns + j) * slot + lane * 4)
        fx.gpu.barrier()
        if const_expr(packed):  # whole-vector stores: each row leaves as one request
            row_chunks = bn // 8
            hc = row_chunks // halves
            ptasks = m * row_chunks
            for it in range_constexpr((ptasks + threads - 1) // threads):
                task = tid + it * threads
                if task < fx.Int32(ptasks):
                    row = task // row_chunks
                    ch = task % row_chunks
                    if const_expr(halves == 1):
                        hb = 0
                        c = ch
                    else:
                        hb = (ch // hc) * (waves * wave_part)
                        c = ch % hc
                    lo_off = hb + (c // 2) * slot + ((c % 2) * 32 + row) * 4
                    hi_off = lo_off + 64
                    lo = fx.ptr_load(part + lo_off, result_type=vec4f)
                    hi = fx.ptr_load(part + hi_off, result_type=vec4f)
                    for w in range_constexpr(1, waves):
                        lo = lo + fx.ptr_load(
                            part + w * wave_part + lo_off, result_type=vec4f
                        )
                        hi = hi + fx.ptr_load(
                            part + w * wave_part + hi_off, result_type=vec4f
                        )
                    v8 = lo.to(fx.BFloat16).shuffle(hi.to(fx.BFloat16), list(range(8)))
                    _bstore(v8, c_rsrc, row * n + n_tile * bn + ch * 8)
        else:
            tasks = ns * 64
            for it in range_constexpr((tasks + threads - 1) // threads):
                task = tid + it * threads
                if task < fx.Int32(tasks):
                    total = fx.ptr_load(part + task * 4, result_type=vec4f)
                    for w in range_constexpr(1, waves):
                        total = total + fx.ptr_load(
                            part + w * wave_part + task * 4, result_type=vec4f
                        )
                    tl = task % 64
                    col = n_tile * bn + (task // 64) * 16 + (tl // 16) * 4
                    _bstore(total.to(fx.BFloat16), c_rsrc, (tl % 16) * n + col)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm_n163840_k256_skinny(C, A, B).launch(
            grid=(n_tiles, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n163840_k256 expects trans_b=True and no bias")
    _launcher(a.shape[0], a.device)(a, b, out)
