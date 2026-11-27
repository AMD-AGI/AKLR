"""FlyDSL bf16 GEMM out = a @ b^T for this schema's n and k: deterministic, one launch per call. Skinny m
splits K across a workgroup's waves and sums them in LDS in a fixed order; larger m runs a tiled,
LDS-pipelined GEMM adapted from aiter's FlyDSL hgemm."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 7168
_K = 768
_LDS_BYTES = 163840  # per CU
_XCDS = 8  # the hardware deals workgroup i to XCD i % _XCDS
_CUS = 256
_AUX_NT = 2  # buffer store cache policy: non-temporal

# m upper bound -> (kind, *builder args); kind "s" is _build_skinny, "r" _build_ring, "l" _build_large
# and "p" _build_pipe, whose parameters name the fields.
_CONFIGS = types.MappingProxyType(
    {
        16: ("s", 4, 2, 8),
        32: ("r", 3, 2, 4),
        48: ("l", 48, 32, 1, 2, 0, 0, 4, 128, 4, 1),
        64: ("l", 64, 32, 2, 2, 0, 0, 5, 128, 8, 1),
        96: ("l", 48, 64, 1, 4, 0, 0, 4, 128, 4, 1),
        128: ("l", 64, 64, 2, 2, 0, 0, 4),
        1024: ("l", 128, 128, 4, 2, 0, 1, 2, 64, 8, 1),
        4096: ("l", 160, 128, 2, 2, 6, 1),
        12288: ("p", 256, 256, 64, 2, 2, 4, 3, 0, True),
        1 << 30: ("p", 256, 256, 64, 2, 2, 4, 6, _AUX_NT, True),
    }
)


# pipelined config -> (row multiple, tail config): the big tile runs over the largest multiple of the
# row count and the remaining rows run as a second launch on a smaller tile.
_PIPE_TAIL_SPLITS = types.MappingProxyType(
    {_CONFIGS[12288]: (256, (96, 64, 128, 3, 2, 4))}
)


# ----------------------------------------------------------------------------- helpers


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


def _bload(res_ty, rsrc, elem_off, aux=0):
    off = std_arith.MulIOp(
        _as_i32(elem_off), fx.arith.constant(res_ty.element_type.width // 8)
    ).result
    return rocdl_d.RawPtrBufferLoadOp(
        res_ty, rsrc, off, fx.arith.constant(0), aux=_aux(aux)
    ).result


def _bstore(data, rsrc, elem_off, aux=0):
    data = _unwrap(fx.arith.unwrap(data))
    dt = data.type
    et = dt.element_type if hasattr(dt, "element_type") else dt
    off = std_arith.MulIOp(_as_i32(elem_off), fx.arith.constant(et.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=_aux(aux))


def _create_llvm_ptr(value, address_space=0):
    value = _unwrap(value)
    if isinstance(value.type, ir.IndexType):
        value = _unwrap(std_arith.IndexCastOp(T.i64, value).result)
    return llvm.IntToPtrOp(ir.Type.parse(f"!llvm.ptr<{address_space}>"), value).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = _unwrap(base_ptr)
    if byte_offset is None:
        dyn = []
        raw = [int(static_byte_offset)]
    else:
        off = _unwrap(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = _unwrap(std_arith.IndexCastOp(T.i64, off).result)
        if static_byte_offset != 0:
            c = std_arith.ConstantOp(
                off.type, ir.IntegerAttr.get(off.type, int(static_byte_offset))
            ).result
            off = _unwrap(std_arith.AddIOp(off, c).result)
        dyn = [off]
        raw = [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


@functools.cache
def _launcher(m):
    cfg = _CONFIGS[min(bound for bound in _CONFIGS if m <= bound)]
    if cfg[0] == "s":
        return _build_skinny(m, *cfg[1:]), True
    if cfg[0] == "r":
        return _build_ring(m, *cfg[1:]), True
    if cfg[0] == "p":
        split = _PIPE_TAIL_SPLITS.get(cfg)
        if split is None or m <= split[0] or m % split[0] == 0:
            return _build_pipe(m, *cfg[1:]), True
        main = m // split[0] * split[0]
        head = _build_pipe(main, *cfg[1:])
        tail = _build_pipe(m - main, *split[1])

        def launch(a, b, out, stream):
            head(a, b, out, stream=stream)
            tail(a[main:], b, out[main:], stream=stream)

        return launch, True
    args = list(cfg[1:]) + [0, 0, 2, 64, 8, 0][len(cfg) - 5:]
    args[9] = 1
    return _build_large(m, *args), False


# ----------------------------------------------------------------------------- skinny


def _build_skinny(m, waves, ns, window):
    """ceil(m/16) MFMA row blocks by a 16*ns column strip per workgroup, A staged in LDS; wave w owns
    K slice [w*K/waves, (w+1)*K/waves). MFMA runs as C^T = B A^T so a lane's four results are four
    consecutive output columns of one row."""
    n, k = _N, _K
    ma = (m + 15) // 16
    bn = 16 * ns
    n_tiles = n // bn
    kslice = k // waves
    steps = kslice // 32
    assert steps * 32 * waves == k
    depth = min(window, steps)
    threads = waves * 64
    groups = ma * ns
    tasks = groups * 64
    A_STRIDE = k + 8  # bf16 elements per staged A row: the pad spreads rows over banks
    a_vecs = ma * 16 * (k // 8)
    part_floats = max(waves * groups * 256, (ma * 16 * A_STRIDE + 1) // 2)
    Partials = fx.Array[fx.Float32, part_floats, 16]

    @flyc.kernel
    def gemm_n7168_k768_skinny(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        n_tile = fx.block_idx.x
        r = lane % 16
        kq = lane // 16
        a_rsrc = _ptr_rsrc_t(A, m * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m * n * 2)
        kbase = wave * kslice + kq * 8
        b_off = [(n_tile * bn + j * 16 + r) * k + kbase for j in range(ns)]

        smem = fx.SharedAllocator()
        part = smem.allocate(Partials).peek().ptr
        lds_i64 = fx.Int64(fx.ptrtoint(part))

        def lds_ptr(elem_off):
            off = arith.index_cast(T.i64, fx.Index(elem_off) * fx.Index(2))
            return _create_llvm_ptr(lds_i64 + fx.Int64(off), address_space=3)

        def a_items():
            items = []
            for it in range_constexpr((a_vecs + threads - 1) // threads):
                v = tid + it * threads
                full = (it + 1) * threads <= a_vecs
                items.append((v, v // (k // 8), v % (k // 8), full))
            return items

        def stage_a_load():
            # The A block, contiguous 16 B per thread; vectors past its end clamp to vector 0 and
            # are not stored.
            vals = []
            for v, arow, ac8, full in a_items():
                if const_expr(full):
                    src = arow * k + ac8 * 8
                else:
                    src = arith.select(v < fx.Int32(a_vecs), arow * k + ac8 * 8, 0)
                vals.append(_bload(T.bf16x8, a_rsrc, src))
            return vals

        def stage_a_store(vals):
            for (v, arow, ac8, full), val in zip(a_items(), vals):
                dst = arow * A_STRIDE + ac8 * 8
                if const_expr(full):
                    llvm.StoreOp(_unwrap(val), lds_ptr(dst), alignment=16)
                else:
                    if v < fx.Int32(a_vecs):
                        llvm.StoreOp(_unwrap(val), lds_ptr(dst), alignment=16)

        def load_b(t):
            return [_bload(T.bf16x8, b_rsrc, b_off[j] + t * 32) for j in range(ns)]

        def lds_a_frag(i, s_idx):
            return llvm.LoadOp(
                T.bf16x8,
                lds_ptr((i * 16 + r) * A_STRIDE + kbase + s_idx * 32),
                alignment=16,
            ).result

        blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(groups)]
        # B loads go out first so their HBM latency overlaps the A staging.
        win = [load_b(j) for j in range(depth)]
        stage_a_store(stage_a_load())
        fx.gpu.barrier()
        for t in range_constexpr(steps):
            bv = win[0]
            av = [lds_a_frag(i, t) for i in range(ma)]
            if const_expr(t + depth < steps):
                win = win[1:] + [load_b(t + depth)]
            else:
                win = win[1:]
            for i in range_constexpr(ma):
                for j in range_constexpr(ns):
                    acc[i * ns + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                        T.f32x4, bv[j], av[i], acc[i * ns + j], 0, 0, blgp
                    ).res

        vec4f = fx.Vector.make_type(4, fx.Float32)
        fx.gpu.barrier()  # the partials overwrite the staged A
        for g in range_constexpr(groups):
            fx.ptr_store(Vector(acc[g]), part + (wave * groups + g) * 256 + lane * 4)
        fx.gpu.barrier()
        for it in range_constexpr((tasks + threads - 1) // threads):
            task = tid + it * threads
            if task < fx.Int32(tasks):
                total = fx.ptr_load(part + task * 4, result_type=vec4f)
                for w in range_constexpr(1, waves):
                    total = total + fx.ptr_load(
                        part + w * groups * 256 + task * 4, result_type=vec4f
                    )
                cast = total.to(fx.BFloat16)
                g = task // 64
                tl = task % 64
                i = g // ns
                j = g % ns
                row = i * 16 + tl % 16
                col = n_tile * bn + j * 16 + (tl // 16) * 4
                _bstore(cast, c_rsrc, row * n + col)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k768_skinny(A, B, C).launch(
            grid=(n_tiles, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def _build_ring(m, waves, ns, slots):
    """The skinny split with A and B moved global -> LDS by DMA, one cache line of K per row per step
    pair, into a wave-private ring of `slots` step-pair buffers; each wave starts its MFMAs once its
    first pair lands, and the wave partials are added in LDS in fixed wave order."""
    n, k = _N, _K
    ma = (m + 15) // 16
    # 8-row A halves actually loaded: a half lying wholly past row m is skipped, its stale LDS
    # only reaches output rows >= m, which the C store drops.
    a_halves = (m + 7) // 8
    bn = 16 * ns
    n_tiles = n // bn
    kslice = k // waves
    assert kslice * waves == k and kslice % 64 == 0
    pairs = kslice // 64
    slots = min(slots, pairs)
    threads = waves * 64
    groups = ma * ns
    per_pair = 2 * ns + a_halves  # 1 KB DMAs issued per step pair
    slot_bytes = 2 * (ma + ns) * 1024
    region = slots * slot_bytes
    assert region >= groups * 1024
    assert waves * region <= _LDS_BYTES, (waves, region)
    Lds = fx.Array[fx.Float32, waves * region // 4, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_n7168_k768_ring(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        n_tile = fx.block_idx.x
        r = lane % 16
        kq = lane // 16
        a_rsrc = _ptr_rsrc_t(A, m * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m * n * 2)

        smem = fx.SharedAllocator()
        part = smem.allocate(Lds).peek().ptr
        lds_i64 = fx.Int64(fx.ptrtoint(part))
        wave_off = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64, fx.Index(wave) * arith.constant(region, index=True)
            ),
        )
        wave_base = _gep(_create_llvm_ptr(lds_i64, address_space=3), wave_off)
        asm = "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds"

        # A 16-row block of one step pair is 2 KB, a cache line per row; row q's 16 B chunk c is stored
        # at physical chunk c ^ ((q>>1)&7). DMA half hh covers rows 8hh..8hh+7, lane L -> row
        # 8hh + L//8, physical chunk L%8.
        drow = lane // 8
        kw = wave * kslice
        lslot = [(lane % 8) ^ ((hh * 4 + drow // 2) % 8) for hh in range(2)]
        a_goff = []
        for i in range_constexpr(ma):
            for hh in range_constexpr(2):
                row = i * 16 + hh * 8 + drow
                if const_expr((i + 1) * 16 > m):
                    row = arith.select(row < fx.Int32(m), row, fx.Int32(0))
                a_goff.append((row * k + kw + lslot[hh] * 8) * 2)
        b_goff = []
        for j in range_constexpr(ns):
            for hh in range_constexpr(2):
                row = n_tile * bn + j * 16 + hh * 8 + drow
                b_goff.append((row * k + kw + lslot[hh] * 8) * 2)
        frag_offs = []
        for h in range_constexpr(2):
            fo = r * 128 + ((h * 4 + kq) ^ ((r // 2) % 8)) * 16
            frag_offs.append(arith.index_cast(T.i64, fx.Index(fo)))

        def issue(rsrc, sb, goff):
            lp = _gep(wave_base, static_byte_offset=sb)
            llvm.InlineAsmOp(
                None,
                [lp, _unwrap(_as_i32(goff)), rsrc],
                asm,
                "s,v,s",
                has_side_effects=True,
            )

        def issue_pair(tp):
            base = (tp % slots) * slot_bytes
            kb = tp * 128
            for x in range_constexpr(2 * ns):
                issue(b_rsrc, base + x * 1024, b_goff[x] + kb)
            for x in range_constexpr(a_halves):
                issue(a_rsrc, base + (2 * ns + x) * 1024, a_goff[x] + kb)

        def frag(tp, blk, h):
            p = _gep(
                wave_base,
                frag_offs[h],
                static_byte_offset=(tp % slots) * slot_bytes + blk * 2048,
            )
            return llvm.LoadOp(T.bf16x8, p, alignment=16).result

        def waitcnt(text):
            llvm.InlineAsmOp(None, [], text, "~{memory}", has_side_effects=True)

        blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(groups)]
        for tp in range_constexpr(slots):
            issue_pair(tp)
        issued = slots
        for tp in range_constexpr(pairs):
            rocdl.sched_barrier(0)
            waitcnt(f"s_waitcnt vmcnt({(issued - tp - 1) * per_pair})")
            rocdl.sched_barrier(0)
            fr = [[frag(tp, blk, h) for blk in range(ns + ma)] for h in range(2)]
            if const_expr(issued < pairs):
                rocdl.sched_barrier(0)
                waitcnt("s_waitcnt lgkmcnt(0)")
                issue_pair(issued)
                issued += 1
                rocdl.sched_barrier(0)
            rocdl.s_setprio(1)
            for h in range_constexpr(2):
                for i in range_constexpr(ma):
                    for j in range_constexpr(ns):
                        acc[i * ns + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                            T.f32x4,
                            fr[h][j],
                            fr[h][ns + i],
                            acc[i * ns + j],
                            0,
                            0,
                            blgp,
                        ).res
            rocdl.s_setprio(0)

        vec4f = fx.Vector.make_type(4, fx.Float32)
        rstride = region // 4
        rocdl.sched_barrier(0)
        waitcnt("s_waitcnt lgkmcnt(0)")
        for g in range_constexpr(groups):
            fx.ptr_store(Vector(acc[g]), part + wave * rstride + g * 256 + lane * 4)
        fx.gpu.barrier()
        # One task = 8 consecutive columns of one row (two lanes' results), stored as 16 B, so
        # consecutive threads write a row's 16*ns columns contiguously.
        cpr = 2 * ns
        tasks8 = ma * 16 * cpr
        for it in range_constexpr((tasks8 + threads - 1) // threads):
            task = tid + it * threads
            lr = task // cpr
            ch = task % cpr
            i = lr // 16
            g = i * ns + ch // 2
            off0 = g * 256 + ((lr % 16) + (ch % 2) * 32) * 4
            halves = []
            for hv in range_constexpr(2):
                total = fx.ptr_load(part + off0 + hv * 64, result_type=vec4f)
                for w in range_constexpr(1, waves):
                    total = total + fx.ptr_load(
                        part + w * rstride + off0 + hv * 64, result_type=vec4f
                    )
                halves.append(_unwrap(fx.arith.unwrap(total)))
            cast = Vector(_vector.shuffle(halves[0], halves[1], list(range(8)))).to(
                fx.BFloat16
            )
            col = n_tile * bn + ch * 8
            if const_expr(tasks8 % threads == 0):
                _bstore(cast, c_rsrc, lr * n + col)
            else:
                # Some passes have more threads than tasks.
                if lr < fx.Int32(ma * 16):
                    _bstore(cast, c_rsrc, lr * n + col)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k768_ring(A, B, C).launch(
            grid=(n_tiles, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{threads},{threads}"},
        )

    return launch


def _ptr_rsrc_t(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


# ----------------------------------------------------------------------------- large


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _build_large(
    m_static,
    TILE_M,
    TILE_N,
    BLOCK_M_WARPS,
    BLOCK_N_WARPS,
    GROUP_M=0,
    C_NT=0,
    STAGES=2,
    TILE_K=64,
    C_VEC=8,
    FRAG_PF=0,
):
    n, k = _N, _K
    N_BLOCKS = n // TILE_N
    assert n % TILE_N == 0
    BLOCK_K = TILE_K
    ks = k
    DMA_BYTES = 16
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = C_VEC  # bf16 per C store
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    FRAG = 8
    WMMA_C_FRAG_VALUES = 4
    WARP_ATOM_M = WMMA_M
    WARP_ATOM_N = WMMA_N
    WARP_ATOM_K = WMMA_K
    BLOCK_K_LOOPS = ks // BLOCK_K
    assert BLOCK_K_LOOPS * BLOCK_K == ks and STAGES <= BLOCK_K_LOOPS
    WARP_K_STEPS = BLOCK_K // WARP_ATOM_K
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WARP_ATOM_M
    WARP_N_STEPS = TILE_N // BLOCK_N_WARPS // WARP_ATOM_N
    WARP_M = WARP_M_STEPS * WARP_ATOM_M
    WARP_N = WARP_N_STEPS * WARP_ATOM_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    BLOCK_N = BLOCK_N_WARPS * WARP_N
    BLOCK_MN_SIZE = BLOCK_M * BLOCK_N
    LDG_C_X_THREADS = BLOCK_N // LDG_VEC_SIZE
    BLOCK_VECS = LDG_VEC_SIZE * BLOCK_THREADS
    LDG_REG_C_COUNT = BLOCK_MN_SIZE // BLOCK_VECS
    assert LDG_REG_C_COUNT * BLOCK_VECS == BLOCK_MN_SIZE, (
        TILE_M,
        TILE_N,
        BLOCK_THREADS,
    )
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    AS_ELEMS = STAGES * BLOCK_M * BLOCK_K
    BS_ELEMS = STAGES * BLOCK_N * BLOCK_K
    C_STRIDE = BLOCK_N + 8
    CMN_ELEMS = BLOCK_M * C_STRIDE
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_A_COUNT_AS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + LDG_REG_A_COUNT_AS
    assert LDG_REG_A_COUNT_AS * LDG_ASYNC_VEC_SIZE * BLOCK_THREADS == BLOCK_M * BLOCK_K
    assert LDG_REG_B_COUNT_AS * LDG_ASYNC_VEC_SIZE * BLOCK_THREADS == BLOCK_N * BLOCK_K
    assert (STAGES - 2) * LDG_WAIT_COUNT <= 63  # vmcnt is 6 bits
    assert STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * DTYPE_BYTES <= _LDS_BYTES
    M_BLOCKS = (m_static + BLOCK_M - 1) // BLOCK_M
    TOTAL = M_BLOCKS * N_BLOCKS

    # One LDS array: the A/B pipeline stages, reused for the C tile after the main loop.
    LdsArray = fx.Array[fx.BFloat16, max(AS_ELEMS + BS_ELEMS, CMN_ELEMS), 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n7168_k768_tiled(
        C: fx.Tensor,
        A: fx.Tensor,
        B: fx.Tensor,
    ):
        m = m_static
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        a_rsrc = _ptr_rsrc_t(A, m_static * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m_static * n * 2)
        lds_base = fx.SharedAllocator().allocate(LdsArray).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        c_lds_ptr = lds_base
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        def _lds_a3_ptr(base_i64, elem_off):
            off_i64 = arith.index_cast(
                T.i64, fx.Index(elem_off) * fx.Index(DTYPE_BYTES)
            )
            return _create_llvm_ptr(base_i64 + fx.Int64(off_i64), address_space=3)

        def as_load(stage, row, col, vec_size):
            elem_off = (
                fx.Int64(stage) * (BLOCK_M * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col)
            )
            return fx.ptr_load(
                a_lds_ptr + elem_off,
                result_type=fx.Vector.make_type(vec_size, fx.BFloat16),
            )

        def bs_load(stage, row, col, vec_size):
            elem_off = (
                fx.Int64(stage) * (BLOCK_N * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col)
            )
            return fx.ptr_load(
                b_lds_ptr + elem_off,
                result_type=fx.Vector.make_type(vec_size, fx.BFloat16),
            )

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE

        pid = fx.block_idx.x
        if const_expr(GROUP_M > 0):
            # Each XCD takes a contiguous run of tiles, walked GROUP_M m-blocks at a time so they
            # share A and B in L2.
            xcd = pid % _XCDS
            lin = xcd * (TOTAL // _XCDS) + pid // _XCDS
            if const_expr(TOTAL % _XCDS):
                lin = lin + arith.select(
                    arith.cmpi(
                        arith.CmpIPredicate.slt, fx.Int32(xcd), fx.Int32(TOTAL % _XCDS)
                    ),
                    fx.Int32(xcd),
                    fx.Int32(TOTAL % _XCDS),
                )
            grp = lin // (GROUP_M * N_BLOCKS)
            first_m = grp * GROUP_M
            gsize = arith.select(
                arith.cmpi(
                    arith.CmpIPredicate.slt,
                    fx.Int32(M_BLOCKS - first_m),
                    fx.Int32(GROUP_M),
                ),
                fx.Int32(M_BLOCKS - first_m),
                fx.Int32(GROUP_M),
            )
            inner = lin % (GROUP_M * N_BLOCKS)
            block_m_idx = first_m + inner % gsize
            block_n_idx = inner // gsize
        else:
            block_m_idx = pid // N_BLOCKS
            block_n_idx = pid % N_BLOCKS
        ks_begin = fx.Int32(0)

        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)

        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_a_m_idx = w_tid % WMMA_M
        ldmatrix_a_k_vec_idx = w_tid // WMMA_M * FRAG
        ldmatrix_b_n_idx = w_tid % WMMA_N
        ldmatrix_b_k_vec_idx = w_tid // WMMA_N * FRAG
        C_FRAGS_LEN = WARP_M_STEPS * WARP_N_STEPS
        c_frags = [acc_init] * C_FRAGS_LEN

        def mma(a_frag, b_frag, c_frag):
            # B first: the result is C^T, so a lane holds 4 consecutive columns of a row.
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
            )

        def __barrier(vmcnt=0):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64, fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True)
            ),
        )

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_A_X_THREADS_AS
            k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
            row_idx = m_offset + fx.Index(m_local_idx)
            safe_row_idx = arith.select(
                arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(m)),
                row_idx,
                fx.Index(0),
            )
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (safe_row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                lds_ptr_base = _lds_a3_ptr(
                    a_lds_i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K)
                )
                lds_ptr = _gep(lds_ptr_base, warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_a_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_A_COUNT_AS):
                lds_ptr = ldg_sts_a_async_one(
                    i, k_offset, lds_stage, lds_ptr if i > 0 else None
                )

        def ldg_sts_b_async_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_B_X_THREADS_AS
            k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
            row_idx = n_offset + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                lds_ptr_base = _lds_a3_ptr(
                    b_lds_i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K)
                )
                lds_ptr = _gep(lds_ptr_base, warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_b_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                lds_ptr = ldg_sts_b_async_one(
                    i, k_offset, lds_stage, lds_ptr if i > 0 else None
                )

        def load_b_frag(s, n_step, warp_atom_k_idx):
            row = warp_n_idx + n_step * WARP_ATOM_N + ldmatrix_b_n_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_b_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return bs_load(s, row, col_in_bytes // DTYPE_BYTES, FRAG)

        def load_a_frag(s, m_step, warp_atom_k_idx):
            row = warp_m_idx + m_step * WARP_ATOM_M + ldmatrix_a_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_a_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return as_load(s, row, col_in_bytes // DTYPE_BYTES, FRAG)

        def ldmatrix_compute_tile_streaming(lds_stage, c_frags):
            s = fx.Index(lds_stage)
            c_new = [cx for cx in c_frags]
            if const_expr(FRAG_PF):
                # Step kk+1's LDS fragments are read before step kk's MFMAs issue.
                nb = [load_b_frag(s, ii, 0) for ii in range_constexpr(WARP_N_STEPS)]
                na = [load_a_frag(s, ii, 0) for ii in range_constexpr(WARP_M_STEPS)]
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WARP_ATOM_K
                if const_expr(FRAG_PF):
                    b_frags, a_frags = nb, na
                    if const_expr(kk + 1 < WARP_K_STEPS):
                        nb = [
                            load_b_frag(s, ii, wk + WARP_ATOM_K)
                            for ii in range_constexpr(WARP_N_STEPS)
                        ]
                        na = [
                            load_a_frag(s, ii, wk + WARP_ATOM_K)
                            for ii in range_constexpr(WARP_M_STEPS)
                        ]
                else:
                    b_frags = [
                        load_b_frag(s, ii, wk) for ii in range_constexpr(WARP_N_STEPS)
                    ]
                    a_frags = [
                        load_a_frag(s, ii, wk) for ii in range_constexpr(WARP_M_STEPS)
                    ]
                rocdl.sched_barrier(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mma(a_frags[ii], b_frags[jj], c_new[c_idx])
            return c_new

        for s in range_constexpr(STAGES - 1):
            ldg_sts_b_async(ks_begin + s * BLOCK_K, s)
            ldg_sts_a_async(ks_begin + s * BLOCK_K, s)
        rocdl.sched_barrier(0)

        def hot_loop_scheduler():
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                rocdl.sched_vmem(1)
            for i in range_constexpr(LDG_REG_A_COUNT_AS):
                rocdl.sched_vmem(1)
            for ki in range_constexpr(WARP_K_STEPS):
                for i in range_constexpr(WARP_N_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_mfma(WARP_N_STEPS)
            rocdl.sched_barrier(0)

        init_state = [ks_begin, arith.constant(0, index=True)] + c_frags
        for bki, state in range(0, BLOCK_K_LOOPS - (STAGES - 1), 1, init=init_state):
            k_offset = state[0]
            current_stage = fx.Index(state[1])
            c_frags = state[2:]
            next_stage = (current_stage + 1) % STAGES
            write_stage = (current_stage + STAGES - 1) % STAGES
            __barrier((STAGES - 2) * LDG_WAIT_COUNT)
            ldg_sts_b_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            ldg_sts_a_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            c_frags_new = ldmatrix_compute_tile_streaming(current_stage, c_frags)
            k_offset_next = k_offset + fx.Int32(BLOCK_K)
            hot_loop_scheduler()
            results = yield [k_offset_next, next_stage] + c_frags_new
        current_stage = fx.Index(results[1])
        c_frags = results[2:]
        for s in range_constexpr(0, STAGES - 1):
            __barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
            c_frags = ldmatrix_compute_tile_streaming(current_stage, c_frags)
            current_stage = (current_stage + 1) % STAGES

        # A lane holds 4 consecutive columns of one row (C^T MFMA); stage the bf16 tile
        # in LDS rows padded by 16 B, then store 16 B per lane.
        st_row = warp_m_idx + w_tid % 16
        st_col = warp_n_idx + (w_tid // 16) * 4
        gpu.barrier()
        for ii in range_constexpr(WARP_M_STEPS):
            for jj in range_constexpr(WARP_N_STEPS):
                cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                fx.ptr_store(
                    cast,
                    c_lds_ptr
                    + fx.Int64(st_row + ii * WARP_ATOM_M) * C_STRIDE
                    + fx.Int64(st_col + jj * WARP_ATOM_N),
                )
        gpu.barrier()
        for i in range_constexpr(LDG_REG_C_COUNT):
            global_tid = BLOCK_THREADS * i + tid
            m_local_idx = global_tid // LDG_C_X_THREADS
            n_local_idx = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
            vec = fx.ptr_load(
                c_lds_ptr + fx.Int64(m_local_idx) * C_STRIDE + fx.Int64(n_local_idx),
                result_type=fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16),
            )
            # Rows at or past m fall outside C's num_records and the store drops them; C is
            # written once and never reread here.
            _bstore(
                vec,
                c_rsrc,
                (m_offset + fx.Index(m_local_idx)) * n
                + n_offset
                + fx.Index(n_local_idx),
                aux=_AUX_NT if C_NT else 0,
            )

    @flyc.jit
    def launch(C: fx.Tensor, A: fx.Tensor, B: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k768_tiled(C, A, B).launch(
            grid=(M_BLOCKS * N_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch


# ----------------------------------------------------------------------------- pipelined
# The 8-wave software-pipelined tile copied from the sibling schemas' _build_tiled: the next tile's
# DMAs are interleaved with the current tile's MFMA clusters.


def _build_pipe(
    m,
    TILE_M,
    TILE_N,
    TILE_K,
    STAGES,
    BLOCK_M_WARPS,
    BLOCK_N_WARPS,
    GROUP_M=0,
    C_AUX=0,
    PERSIST=False,
):
    n, k = _N, _K
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    DMA_BYTES = 16
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 32
    WMMA_FRAG_VALUES = 8
    WMMA_C_FRAG_VALUES = 4
    BLOCK_K = TILE_K
    BLOCK_K_LOOPS = k // BLOCK_K
    assert k % BLOCK_K == 0 and BLOCK_K_LOOPS >= STAGES
    WARP_K_STEPS = BLOCK_K // WMMA_K
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WMMA_M
    WARP_N_STEPS = TILE_N // BLOCK_N_WARPS // WMMA_N
    assert WARP_M_STEPS >= 1 and WARP_N_STEPS >= 1
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    BLOCK_N = BLOCK_N_WARPS * WARP_N
    assert BLOCK_M == TILE_M and BLOCK_N == TILE_N and n % BLOCK_N == 0
    N_BLOCKS = n // BLOCK_N
    M_BLOCKS = (m + BLOCK_M - 1) // BLOCK_M
    LDG_C_X_THREADS = BLOCK_N // LDG_VEC_SIZE
    C_VECS = BLOCK_M * BLOCK_N // LDG_VEC_SIZE
    LDG_REG_C_COUNT = (C_VECS + BLOCK_THREADS - 1) // BLOCK_THREADS
    C_PARTIAL = C_VECS % BLOCK_THREADS != 0
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    AS_ELEMS = STAGES * BLOCK_M * BLOCK_K
    BS_ELEMS = STAGES * BLOCK_N * BLOCK_K
    # The MFMA operands are swapped so a lane holds consecutive n of one m row; C is staged in LDS
    # at a row stride padded by one store vector, which keeps the vector reads aligned.
    C_STRIDE = BLOCK_N + LDG_VEC_SIZE
    CMN_ELEMS = BLOCK_M * C_STRIDE
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CMN_ELEMS)
    TILES = M_BLOCKS * N_BLOCKS
    GRID = min(_CUS, TILES) if PERSIST else TILES
    if PERSIST:
        # One workgroup per CU walks tiles _CUS apart, loading the next tile's first K stage while
        # the current one drains; each wave stages C through its own LDS slice past the ring.
        assert STAGES == 2 and GROUP_M > 0
        PERSIST_EVEN = TILES % _CUS == 0
        PERSIST_TPW = TILES // _CUS
        SLICE_M_STEPS = 2
        SLICE_ROWS = SLICE_M_STEPS * WMMA_M
        SLICE_ELEMS = SLICE_ROWS * WARP_N
        ROW_VECS = WARP_N // LDG_VEC_SIZE
        PASS_ROWS = WARP_SIZE // ROW_VECS
        assert WARP_M_STEPS % SLICE_M_STEPS == 0 and SLICE_ROWS % PASS_ROWS == 0
        LDS_ELEMS = AS_ELEMS + BS_ELEMS + BLOCK_M_WARPS * BLOCK_N_WARPS * SLICE_ELEMS
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    USE_8WAVE_PIPE = (
        BLOCK_M in (128, 160, 192, 256)
        and BLOCK_N == 256
        and BLOCK_K == 64
        and STAGES in (2, 3)
        and LDG_REG_B_COUNT_AS == 4
        and BLOCK_M_WARPS == 2
        and BLOCK_N_WARPS == 4
    )
    # The persistent grid runs the 8-wave pipeline and the one-shot grid only the small tail tile.
    assert USE_8WAVE_PIPE == PERSIST
    A_LOADS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    assert BLOCK_M * BLOCK_K % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert BLOCK_N * BLOCK_K % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert A_LOADS >= 1 and LDG_REG_B_COUNT_AS >= 1
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + A_LOADS
    assert (STAGES - 2) * LDG_WAIT_COUNT < 63
    A_SLOT1 = (A_LOADS + 1) // 2
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]
    VALUE_ATTRS = {"rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"}
    if USE_8WAVE_PIPE:
        VALUE_ATTRS["rocdl.waves_per_eu"] = 2

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n7168_k768_pipe(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        bf16x8_ty = fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16)
        a_rsrc = _ptr_rsrc_t(A, m * k * DTYPE_BYTES)
        b_rsrc = _ptr_rsrc_t(B, n * k * DTYPE_BYTES)
        c_rsrc = _ptr_rsrc_t(C, m * n * DTYPE_BYTES)
        lds_base = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        c_lds_ptr = lds_base
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        def as_load(stage, row, col):
            elem_off = (
                fx.Int64(stage) * (BLOCK_M * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col)
            )
            return fx.ptr_load(a_lds_ptr + elem_off, result_type=bf16x8_ty)

        def bs_load(stage, row, col):
            elem_off = (
                fx.Int64(stage) * (BLOCK_N * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col)
            )
            return fx.ptr_load(b_lds_ptr + elem_off, result_type=bf16x8_ty)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        pid = fx.block_idx.x

        def tile_coords(tile):
            # Workgroups go round-robin to the XCDs; give each XCD a contiguous run of tiles,
            # walked in GROUP_M-row groups, so the tiles that share an XCD's L2 share A and B.
            T_XCD = TILES // _XCDS
            xcd_tile = (tile % _XCDS) * T_XCD + tile // _XCDS
            if const_expr(TILES % _XCDS):
                xcd_tile = (tile < fx.Int32(T_XCD * _XCDS)).select(xcd_tile, tile)
            group_tiles = GROUP_M * N_BLOCKS
            first_m = xcd_tile // group_tiles * GROUP_M
            in_group = xcd_tile % group_tiles
            gsz = fx.min(fx.Int32(M_BLOCKS) - first_m, fx.Int32(GROUP_M))
            return first_m + in_group % gsz, in_group // gsz

        if const_expr(GROUP_M > 0):
            block_m_idx, block_n_idx = tile_coords(pid)
        else:
            block_m_idx = pid // N_BLOCKS
            block_n_idx = pid % N_BLOCKS
        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)
        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_m_idx = w_tid % WMMA_M
        ldmatrix_k_vec_idx = w_tid // WMMA_M * WMMA_FRAG_VALUES
        c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)

        def mfma(a_frag, b_frag, c_frag):
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
            )

        def wait_barrier(vmcnt=0):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64,
                fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True),
            ),
        )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None, mo=None):
            if const_expr(mo is None):
                mo = m_offset
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_A_X_THREADS_AS
            k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
            # Rows past m fall outside the buffer bound and read zero without memory traffic;
            # they only feed output rows that are never stored.
            row_idx = mo + fx.Index(m_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K * DTYPE_BYTES)
                )
                lds_ptr = _gep(
                    _create_llvm_ptr(a_lds_i64 + fx.Int64(stage_off), address_space=3),
                    warp_offset,
                    static_byte_offset=ii * BLOCK_THREADS * DMA_BYTES,
                )
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_a_async(k_offset, lds_stage, mo=None):
            lds_ptr = None
            for i in range_constexpr(A_LOADS):
                lds_ptr = ldg_sts_a_async_one(i, k_offset, lds_stage, lds_ptr, mo)

        def ldg_sts_b_async_one(ii, k_offset, write_stage, lds_ptr=None, no=None):
            if const_expr(no is None):
                no = n_offset
            global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_B_X_THREADS_AS
            k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
            row_idx = no + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K * DTYPE_BYTES)
                )
                lds_ptr = _gep(
                    _create_llvm_ptr(b_lds_i64 + fx.Int64(stage_off), address_space=3),
                    warp_offset,
                )
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_b_async(k_offset, lds_stage, no=None):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                lds_ptr = ldg_sts_b_async_one(i, k_offset, lds_stage, lds_ptr, no)

        def load_b_frag(s, n_step, warp_atom_k_idx):
            row = warp_n_idx + n_step * WMMA_N + ldmatrix_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return bs_load(s, row, col_in_bytes // DTYPE_BYTES)

        def load_a_frag(s, m_step, warp_atom_k_idx):
            row = warp_m_idx + m_step * WMMA_M + ldmatrix_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return as_load(s, row, col_in_bytes // DTYPE_BYTES)

        def ldmatrix_compute_tile_streaming(lds_stage, c_frags):
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                b_frags = [
                    load_b_frag(s, ii, wk) for ii in range_constexpr(WARP_N_STEPS)
                ]
                a_frags = [
                    load_a_frag(s, ii, wk) for ii in range_constexpr(WARP_M_STEPS)
                ]
                rocdl.sched_barrier(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mfma(a_frags[ii], b_frags[jj], c_new[c_idx])
            return c_new

        M_LO = (WARP_M_STEPS + 1) // 2
        M_HI = WARP_M_STEPS - M_LO
        N_HALF = WARP_N_STEPS // 2

        def async_copy_ldmatrix_compute_tile_streaming(
            lds_stage, c_frags, k_offset_next_tile, write_stage, mo, no
        ):
            # Each operand read is issued one MFMA cluster before its first use: b1 ahead of C1,
            # a1 ahead of C2, and the next K step's b0/a0 ahead of C4.
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            lds_ptr_a = None
            lds_ptr_b = None
            pre = None
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                if const_expr(kk == 0):
                    lds_ptr_b = ldg_sts_b_async_one(
                        0, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                    lds_ptr_b = ldg_sts_b_async_one(
                        1, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                if const_expr(pre is None):
                    b0 = [load_b_frag(s, ni, wk) for ni in range_constexpr(N_HALF)]
                    a0 = [load_a_frag(s, mi, wk) for mi in range_constexpr(M_LO)]
                else:
                    b0, a0 = pre
                    pre = None
                b1 = [load_b_frag(s, N_HALF + ni, wk) for ni in range_constexpr(N_HALF)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a0[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    for ai in range_constexpr(A_SLOT1):
                        lds_ptr_a = ldg_sts_a_async_one(
                            ai, k_offset_next_tile, write_stage, lds_ptr_a, mo
                        )
                a1 = [load_a_frag(s, M_LO + mi, wk) for mi in range_constexpr(M_HI)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma(a0[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    lds_ptr_b = ldg_sts_b_async_one(
                        2, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                    lds_ptr_b = ldg_sts_b_async_one(
                        3, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a1[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    for ai in range_constexpr(A_SLOT1, A_LOADS):
                        lds_ptr_a = ldg_sts_a_async_one(
                            ai, k_offset_next_tile, write_stage, lds_ptr_a, mo
                        )
                if const_expr(kk + 1 < WARP_K_STEPS):
                    wk2 = (kk + 1) * WMMA_K
                    pre = (
                        [load_b_frag(s, ni, wk2) for ni in range_constexpr(N_HALF)],
                        [load_a_frag(s, mi, wk2) for mi in range_constexpr(M_LO)],
                    )
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma(a1[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
            return c_new

        def hot_loop_scheduler():
            if const_expr(USE_8WAVE_PIPE):
                for ki in range_constexpr(WARP_K_STEPS):
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(2)
                        rocdl.sched_dsrd(N_HALF + M_LO)
                    rocdl.sched_dsrd(N_HALF)
                    rocdl.sched_mfma(M_LO * N_HALF)
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(A_SLOT1)
                    rocdl.sched_dsrd(M_HI)
                    rocdl.sched_mfma(M_LO * N_HALF)
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(2)
                    rocdl.sched_mfma(M_HI * N_HALF)
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(A_LOADS - A_SLOT1)
                    if const_expr(ki + 1 < WARP_K_STEPS):
                        rocdl.sched_dsrd(N_HALF + M_LO)
                    rocdl.sched_mfma(M_HI * N_HALF)
            else:
                for i in range_constexpr(LDG_REG_B_COUNT_AS):
                    rocdl.sched_vmem(1)
                for i in range_constexpr(A_LOADS):
                    rocdl.sched_vmem(1)
                for ki in range_constexpr(WARP_K_STEPS):
                    for i in range_constexpr(WARP_N_STEPS):
                        rocdl.sched_dsrd(1)
                    for i in range_constexpr(WARP_M_STEPS):
                        rocdl.sched_dsrd(1)
                    for i in range_constexpr(WARP_M_STEPS):
                        rocdl.sched_mfma(WARP_N_STEPS)
            rocdl.sched_barrier(0)

        def epilogue_slice(c_frags, bm, bn):
            # Fragments go to the slice a round of SLICE_ROWS rows at a time and come back as whole
            # row vectors for the store; vectors are XOR-swizzled by row against bank conflicts.
            slice_base = fx.Int64(AS_ELEMS + BS_ELEMS) + fx.Int64(wid) * SLICE_ELEMS
            w_row = w_tid % WMMA_N
            w_quad = w_tid // WMMA_N
            r_row_lo = w_tid // ROW_VECS
            r_vec = w_tid % ROW_VECS
            row_base = bm * BLOCK_M + warp_m_idx
            col = bn * BLOCK_N + warp_n_idx + r_vec * LDG_VEC_SIZE
            quads = LDG_VEC_SIZE // WMMA_C_FRAG_VALUES
            for r in range_constexpr(WARP_M_STEPS // SLICE_M_STEPS):
                for i2 in range_constexpr(SLICE_M_STEPS):
                    ii = SLICE_M_STEPS * r + i2
                    srow = i2 * WMMA_M + w_row
                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        vec_i = jj * (WMMA_N // LDG_VEC_SIZE) + w_quad // quads
                        e = (
                            srow * WARP_N
                            + (vec_i ^ (srow % ROW_VECS)) * LDG_VEC_SIZE
                            + (w_quad % quads) * WMMA_C_FRAG_VALUES
                        )
                        fx.ptr_store(cast, lds_base + (slice_base + fx.Int64(e)))
                for q in range_constexpr(SLICE_ROWS // PASS_ROWS):
                    srow = q * PASS_ROWS + r_row_lo
                    e = srow * WARP_N + (r_vec ^ (srow % ROW_VECS)) * LDG_VEC_SIZE
                    vec = fx.ptr_load(
                        lds_base + (slice_base + fx.Int64(e)), result_type=bf16x8_ty
                    )
                    m_global = row_base + r * SLICE_ROWS + srow
                    if const_expr(m % BLOCK_M == 0):
                        _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                    else:
                        if m_global < fx.Int32(m):
                            _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)

        if const_expr(PERSIST):
            ldg_sts_b_async(fx.Int32(0), 0)
            ldg_sts_a_async(fx.Int32(0), 0)
            rocdl.sched_barrier(0)
            if const_expr(PERSIST_EVEN):
                n_walk = PERSIST_TPW
            else:
                n_walk = (fx.Int32(TILES + _CUS - 1) - pid) // _CUS
            for t in range(n_walk):
                tile = pid + t * _CUS
                bm, bn = tile_coords(tile)
                if const_expr(PERSIST_EVEN):
                    tile_next = (t + 1 < PERSIST_TPW).select(tile + _CUS, tile)
                else:
                    tile_next = (tile + _CUS < fx.Int32(TILES)).select(
                        tile + _CUS, tile
                    )
                bm2, bn2 = tile_coords(tile_next)
                mo = fx.Index(bm * BLOCK_M)
                no = fx.Index(bn * BLOCK_N)
                init_p = [fx.Int32(0), arith.constant(0, index=True)] + c_frags
                for bki, state in range(0, BLOCK_K_LOOPS - 1, 1, init=init_p):
                    k_offset = state[0]
                    current_stage = fx.Index(state[1])
                    cf = state[2:]
                    next_stage = (current_stage + 1) % STAGES
                    wait_barrier(0)
                    cf_new = async_copy_ldmatrix_compute_tile_streaming(
                        current_stage, cf, k_offset + BLOCK_K, next_stage, mo, no
                    )
                    hot_loop_scheduler()
                    results = yield [k_offset + fx.Int32(BLOCK_K), next_stage] + cf_new
                cur = fx.Index(results[1])
                cf = results[2:]
                wait_barrier(0)
                # Every wave is past its reads of stage 0: start the next tile's first stage.
                ldg_sts_b_async(fx.Int32(0), 0, fx.Index(bn2 * BLOCK_N))
                ldg_sts_a_async(fx.Int32(0), 0, fx.Index(bm2 * BLOCK_M))
                cf = ldmatrix_compute_tile_streaming(cur, cf)
                epilogue_slice(cf, bm, bn)
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
        else:
            ks_begin = fx.Int32(0)
            for s in range_constexpr(STAGES - 1):
                ldg_sts_b_async(ks_begin + s * BLOCK_K, s)
                ldg_sts_a_async(ks_begin + s * BLOCK_K, s)
            rocdl.sched_barrier(0)

            init_state = [ks_begin, arith.constant(0, index=True)] + c_frags
            for bki, state in range(
                0, BLOCK_K_LOOPS - (STAGES - 1), 1, init=init_state
            ):
                k_offset = state[0]
                current_stage = fx.Index(state[1])
                c_frags = state[2:]
                next_stage = (current_stage + 1) % STAGES
                write_stage = (current_stage + STAGES - 1) % STAGES
                wait_barrier((STAGES - 2) * LDG_WAIT_COUNT)
                ldg_sts_b_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
                ldg_sts_a_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
                c_frags_new = ldmatrix_compute_tile_streaming(current_stage, c_frags)
                k_offset_next = k_offset + fx.Int32(BLOCK_K)
                hot_loop_scheduler()
                results = yield [k_offset_next, next_stage] + c_frags_new
            current_stage = fx.Index(results[1])
            c_frags = results[2:]
            for s in range_constexpr(0, STAGES - 1):
                wait_barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
                c_frags = ldmatrix_compute_tile_streaming(current_stage, c_frags)
                current_stage = (current_stage + 1) % STAGES

            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            fx.gpu.barrier()
            for ii in range_constexpr(WARP_M_STEPS):
                for jj in range_constexpr(WARP_N_STEPS):
                    cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                    lds_m = fx.Int64(warp_m_idx + ii * WMMA_M + c_n_idx)
                    lds_n = fx.Int64(warp_n_idx + jj * WMMA_N + c_m_vec_idx)
                    fx.ptr_store(cast, c_lds_ptr + (lds_m * C_STRIDE + lds_n))
            fx.gpu.barrier()
            for i in range_constexpr(LDG_REG_C_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local = global_tid // LDG_C_X_THREADS
                n_local = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
                m_global = block_m_idx * BLOCK_M + m_local
                ok = m_global < fx.Int32(m)
                if const_expr(C_PARTIAL):
                    ok = ok & (fx.Int32(global_tid) < fx.Int32(C_VECS))
                if ok:
                    vec = fx.ptr_load(
                        c_lds_ptr + (fx.Int64(m_local) * C_STRIDE + fx.Int64(n_local)),
                        result_type=bf16x8_ty,
                    )
                    _bstore(
                        vec,
                        c_rsrc,
                        m_global * n + block_n_idx * BLOCK_N + n_local,
                        aux=C_AUX,
                    )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k768_pipe(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=VALUE_ATTRS,
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n7168_k768 expects trans_b=True and no bias")
    launch, skinny = _launcher(a.shape[0])
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    if skinny:
        launch(a, b, out, stream=stream)
    else:
        launch(out, a, b, stream=stream)
