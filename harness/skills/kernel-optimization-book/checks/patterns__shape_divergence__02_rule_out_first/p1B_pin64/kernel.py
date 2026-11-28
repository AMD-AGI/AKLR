"""bf16 GEMM out[m, 896] = a[m, 7168] @ b[896, 7168]^T on gfx950, written in FlyDSL.

One launch per call. Each workgroup owns a block_m x block_n tile of the output over K / k_splits
(that range split across the waves of the workgroup, partials summed in LDS in fixed order). With
k_splits > 1 the splits of a tile fold inside the launch without waiting for each other: each
writes its partial, tagged with this dispatch's id, to per-call scratch at device scope, and a
split that finds all partials of an output vector tagged sums them in fp32 in split order and
writes the vector, so the result is bitwise reproducible and no state is shared between calls.
A partial of an 8-column vector is either its sums rounded to bf16 (two tagged chunks, or, in
half-vector form, two tagged 16-byte units of 4 sums each, one per fold thread) or, packed, one
tagged 16-byte chunk of block floating point (a shared exponent and 10- to 12-bit fields). Helper
waves can join a workgroup for the fold only: they skip the K loop and fold the half-vector units.
With one m-block only the m existing rows are folded. The tile shape, K chunk, LDS ring depth,
wave count, split count, partial format and whether the waves take contiguous or interleaved K
chunks are chosen per m.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.extras import types as T
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T as FT

# V# flags word (bits 127:96) on CDNA: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32-bit)
_CDNA_BUFFER_FLAGS = (7 << 12) | (4 << 15)


def _unwrap_value(value):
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


def get_element_ptr(base_ptr, byte_offset=None, static_byte_offset=0):
    """An LLVM GEP over i8 from a base pointer plus a dynamic and a static byte offset."""
    base_ptr = _unwrap_value(base_ptr)
    if byte_offset is None:
        dynamic_indices = []
        raw_constant_indices = [int(static_byte_offset)]
    else:
        offset_val = _unwrap_value(byte_offset)
        if isinstance(offset_val.type, ir.IndexType):
            offset_val = fx.Int64(offset_val).ir_value()
        if static_byte_offset != 0:
            from flydsl._mlir.dialects import arith as std_arith

            static_attr = ir.IntegerAttr.get(offset_val.type, int(static_byte_offset))
            static_const = _unwrap_value(std_arith.ConstantOp(offset_val.type, static_attr).result)
            offset_val = _unwrap_value(std_arith.AddIOp(offset_val, static_const).result)
        dynamic_indices = [offset_val]
        raw_constant_indices = [-(2**31)]
    return llvm.GEPOp(
        base_ptr.type, base_ptr, dynamic_indices, raw_constant_indices, T.i8(), None
    ).result


def create_buffer_resource_from_addr(addr_i64, *, num_records_bytes):
    """A buffer resource over [addr, addr + num_records_bytes); reads past it return 0, writes are dropped."""
    addr_i64 = _unwrap_value(addr_i64)
    ptr_type = fx.PointerType.get(T.i8(), fx.AddressSpace.Generic, 1)
    base_ptr = fx.to_llvm_ptr(fx.inttoptr(ptr_type, addr_i64))
    flags = fx.Int32(_CDNA_BUFFER_FLAGS).ir_value()
    stride = fx.Int16(0).ir_value()
    if isinstance(num_records_bytes, int):
        num_records = fx.Int64(max(0, min(int(num_records_bytes), 0xFFFFFFFF))).ir_value()
    else:
        num_records = fx.Int64(_unwrap_value(num_records_bytes)).ir_value()
    rsrc_type = ir.Type.parse("!llvm.ptr<8>")
    return fx.rocdl.make_buffer_rsrc(rsrc_type, base_ptr, stride, num_records, flags)


def buffer_store(data, rsrc, offset):
    """Store ``data`` at element offset ``offset`` of the buffer ``rsrc``."""
    data = _unwrap_value(data)
    rsrc = _unwrap_value(rsrc)
    offset = fx.Int32(_unwrap_value(offset))
    data_type = data.type
    element_type = data_type.element_type if hasattr(data_type, "element_type") else data_type
    offset = offset * (element_type.width // 8)
    aux = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
    fx.rocdl.raw_ptr_buffer_store(data, rsrc, offset.ir_value(), fx.Int32(0).ir_value(), aux=aux)


def create_llvm_ptr(value, address_space):
    pt = fx.PointerType.get(fx.Int32.ir_type, address_space=address_space, alignment=4)
    ptr = fx.to_llvm_ptr(fx.inttoptr(pt, value))
    return ptr._value if hasattr(ptr, "_value") else ptr


def _tie(vecs, scalars):
    """Pass ``vecs`` (i32 vectors) and ``scalars`` (f32) through one ordered identity asm statement.

    Its outputs are new values, so whatever produced ``scalars`` runs before it and whatever
    consumes ``vecs`` after it, and no load moves past it.
    """
    vals = [_unwrap_value(v.ir_value() if hasattr(v, "ir_value") else v) for v in vecs + scalars]
    if len(vals) == 1:
        res = llvm.InlineAsmOp(vals[0].type, vals, "", "=v,0", has_side_effects=True).result
        outs = [res]
    else:
        st = llvm.StructType.get_literal([v.type for v in vals])
        cons = ",".join(["=v"] * len(vals) + [str(i) for i in range(len(vals))])
        res = llvm.InlineAsmOp(st, vals, "", cons, has_side_effects=True).result
        outs = [llvm.extractvalue(v.type, res, [i]) for i, v in enumerate(vals)]
    new_vecs = []
    for v, o in zip(vecs, outs):
        w = ir.VectorType(o.type).shape[0]
        new_vecs.append(fx.Vector(o, (w,), fx.Int32))
    new_scalars = [fx.Float32(o) for o in outs[len(vecs):]]
    return new_vecs, new_scalars


WAVE_SIZE = 64
DMA_VEC = 8
MFMA_K = 32
GFX950_NUM_XCDS = 8
REDUCE_ROW_PAD = 4
# packed split-K partial fields of one 8-column vector: (word, bit offset, width)
_FIELDS = ((0, 0, 11), (0, 11, 11), (0, 22, 10), (1, 0, 11), (1, 11, 11), (1, 22, 10),
           (2, 0, 12), (2, 12, 12))


def _part_bytes(packed, half=False):
    """Scratch bytes of one split's partial of one 8-column vector."""
    if half:
        return 32
    return 16 if packed else 24
LDS_CAPACITY = 160 * 1024


def skinny_config_error(n, k, block_m, block_n, block_k, stages, k_waves, m_blocks, xcd_m=0,
                        k_splits=1, fold_rows=0):
    """Why (N, K, config) cannot run on this kernel, or None."""
    if block_k < MFMA_K or block_k % MFMA_K or WAVE_SIZE % (block_k // DMA_VEC):
        return "block_k"
    rows_per_dma = WAVE_SIZE // (block_k // DMA_VEC)
    if block_m % rows_per_dma or block_n % rows_per_dma:
        return "rows_per_dma"
    if block_n % 8 and not (block_m <= 16 and block_n % 4 == 0):
        return "block_n % 8"
    if n % block_n:
        return "n % block_n"
    if m_blocks > 1 and block_m > 16 and block_m % 16:
        return "multi m-block needs block_m % 16 == 0"
    if xcd_m and (GFX950_NUM_XCDS % xcd_m or m_blocks % xcd_m
                  or (n // block_n) % (GFX950_NUM_XCDS // xcd_m)):
        return "xcd grouping"
    if k_waves < 1 or k_splits < 1 or k % (k_splits * k_waves * block_k):
        return "k % (k_splits * k_waves * block_k)"
    if k_splits > 1:
        if block_m <= 16 or xcd_m:
            return "split-K needs block_m > 16 and no xcd grouping"
        if (m_blocks * (n // block_n) * k_splits) % GFX950_NUM_XCDS:
            return "split-K grid % 8"
    chunks = k // k_splits // k_waves // block_k
    st = min(stages, chunks)
    ipc = (block_m + block_n) // rows_per_dma
    a_insts = block_m // rows_per_dma
    a_live = min(a_insts, -(-fold_rows // rows_per_dma)) if fold_rows else a_insts
    # the prologue puts all st chunks' issued loads in flight before the first wait
    if st * (ipc - (a_insts - a_live)) > 63:
        return "vmcnt"
    wave_elems = st * (block_m + block_n) * block_k
    mf, nf = (block_m + 15) // 16, (block_n + 15) // 16
    if block_m <= 16:
        reduce_elems = mf * nf * WAVE_SIZE * 4
    else:
        reduce_elems = mf * 16 * (nf * 16 + REDUCE_ROW_PAD)
    if reduce_elems * 2 > wave_elems:
        return "partials do not fit"
    if block_m <= 16:
        if mf * (block_n // 4) * 16 > k_waves * WAVE_SIZE * 64:
            return "epilogue"
    if k_waves * wave_elems * 2 > LDS_CAPACITY:
        return "lds"
    return None


def build_skinny(n, k, block_m, block_n, block_k, stages, k_waves, m_blocks, xcd_m=0, k_splits=1,
                 fold_rows=0, packed=False, interleave=False, half=False, helper_waves=0):
    err = skinny_config_error(n, k, block_m, block_n, block_k, stages, k_waves, m_blocks, xcd_m,
                              k_splits, fold_rows)
    if err is not None:
        raise ValueError(f"skinny config {block_m}x{block_n}x{block_k}x{stages}w{k_waves}: {err}")
    TA, TN, KC, K_WAVES = block_m, block_n, block_k, k_waves
    MF = (TA + 15) // 16
    MF_LIVE = -(-fold_rows // 16) if fold_rows else MF
    TM = MF * 16
    NF = (TN + 15) // 16
    TNP = NF * 16
    N_BLOCKS = n // TN
    M_BLOCKS = m_blocks
    S = k_splits
    KSPLIT = k // S
    KS = KSPLIT // K_WAVES
    CHUNKS = KS // KC
    ST = min(stages, CHUNKS)
    CPR = KC // DMA_VEC
    ROWS_PER_INST = WAVE_SIZE // CPR
    R = TA + TN
    IPC = R // ROWS_PER_INST
    A_INSTS = TA // ROWS_PER_INST
    # with one m-block of fold_rows < block_m rows, the A rows past them are neither loaded nor
    # multiplied: an output row depends only on its own A row, and those rows are never stored
    A_LIVE = min(A_INSTS, -(-fold_rows // ROWS_PER_INST)) if fold_rows else A_INSTS
    ISSUED = IPC - (A_INSTS - A_LIVE)
    STEPS = KC // MFMA_K
    INTERLEAVE = interleave and K_WAVES > 1
    KSTEP = K_WAVES * KC if INTERLEAVE else KC
    STAGE_ELEMS = R * KC
    WAVE_ELEMS = ST * STAGE_ELEMS
    PACKED = packed and k_splits > 1
    # half: a split's partial of a vector is published as two 16-byte units of 4 bf16 sums each,
    # one per fold thread; helper waves join only the fold and skip the K loop
    HALF = half and k_splits > 1 and not PACKED
    HW = helper_waves if HALF else 0
    BLOCK_THREADS = (K_WAVES + HW) * WAVE_SIZE
    LDS_ELEMS = K_WAVES * WAVE_ELEMS
    SWAPPED = TA <= 16
    TNR = TNP + REDUCE_ROW_PAD
    EPI_SLOTS = MF * (TN // 4) * 16
    VEC_PER_ROW = TN // DMA_VEC
    OUT_VECS = TM * VEC_PER_ROW
    ROW_GROUP = max(1, 16 // CPR)
    XCD = GFX950_NUM_XCDS if N_BLOCKS % GFX950_NUM_XCDS == 0 else 0
    # 2-D XCD grouping: workgroups are dealt round-robin over the XCDs in launch order; give
    # each XCD a compact (SBM m-blocks) x (SBN n-blocks) block of tiles
    XM = xcd_m
    XN = GFX950_NUM_XCDS // XM if XM else 0
    SBM = M_BLOCKS // XM if XM else 0
    SBN = N_BLOCKS // XN if XM else 0
    # split-K: S workgroups per output tile, each over K / S; 1-D grid of TILES * S workgroups
    TILES = M_BLOCKS * N_BLOCKS
    GRID = TILES * S
    PER_XCD = GRID // GFX950_NUM_XCDS
    # each XCD streams one K slab when S divides the XCD count, so A crosses the fabric 8 / S times
    SPLIT_XCD = S > 1 and GFX950_NUM_XCDS % S == 0 and TILES % (GFX950_NUM_XCDS // S) == 0
    # with one m-block, the split-K fold carries only the fold_rows rows that exist
    FOLD_VECS = (fold_rows if fold_rows else TM) * VEC_PER_ROW
    PART_TILE_BYTES = S * FOLD_VECS * _part_bytes(PACKED, HALF)

    def swz(r, c):
        return c ^ ((r // ROW_GROUP) % CPR)

    @fx.struct
    class SkinnyLdsShared:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    KERNEL_NAME = f"gemm_bf16_ff_t{TA}x{TN}x{KC}x{ST}_w{K_WAVES}_mb{M_BLOCKS}_x{XM}_s{S}" + (
        f"_r{fold_rows}" if fold_rows else ""
    ) + ("_bfp" if PACKED else "") + ("_il" if INTERLEAVE else "") + (
        f"_h{HW}" if HALF else "")

    def mfma(a_fr, b_fr, acc):
        return rocdl.mfma_f32_16x16x32_bf16(FT.f32x4, [a_fr, b_fr, acc, 0, 0, 0])

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def skinny_kernel(
        C: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        W: fx.Pointer,
        m: fx.Int32,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)
        if const_expr(S > 1):
            lin = fx.Index(fx.block_idx.x)
            xcd = lin % GFX950_NUM_XCDS
            idx = lin // GFX950_NUM_XCDS
            if const_expr(SPLIT_XCD):
                s_id = xcd % S
                tile = (xcd // S) * PER_XCD + idx
            else:
                j_lin = xcd * PER_XCD + idx
                s_id = j_lin % S
                tile = j_lin // S
            mb_id = tile % M_BLOCKS
            nb_id = tile // M_BLOCKS
        elif const_expr(XM > 0):
            lin = fx.Index(fx.block_idx.y) * N_BLOCKS + fx.Index(fx.block_idx.x)
            xcd = lin % GFX950_NUM_XCDS
            idx = lin // GFX950_NUM_XCDS
            mb_id = (xcd // XN) * SBM + idx // SBN
            nb_id = (xcd % XN) * SBN + idx % SBN
        else:
            mb_id = fx.Index(fx.block_idx.y)
        if const_expr(M_BLOCKS > 1):
            m0 = mb_id * TA
            a_base = fx.Int64(ptrtoint(A)) + fx.Int64(m0) * (k * 2)
            c_base = fx.Int64(ptrtoint(C)) + fx.Int64(m0) * (n * 2)
            rows = fx.Int64(m) - fx.Int64(m0)
        else:
            a_base = fx.Int64(ptrtoint(A))
            c_base = fx.Int64(ptrtoint(C))
            rows = fx.Int64(m)
        a_rsrc = create_buffer_resource_from_addr(
            a_base, num_records_bytes=rows * (k * 2)
        )
        if const_expr(M_BLOCKS > 1):
            # MFMA rows past this tile's block_m belong to the next tile: drop them
            rows_c = (rows < TA).select(rows, fx.Int64(TA))
        else:
            rows_c = rows
        c_rsrc = create_buffer_resource_from_addr(
            c_base, num_records_bytes=rows_c * (n * 2)
        )
        lds = fx.SharedAllocator().allocate(SkinnyLdsShared).peek()
        buf_ptr = lds.buf.ptr
        red_ptr = fx.recast_iter(fx.Float32, buf_ptr)

        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        ln = lane % 16
        lg = lane // 16
        if const_expr(XM > 0 or S > 1):
            n0 = nb_id * TN
        elif const_expr(XCD > 0):
            bid = fx.Index(fx.block_idx.x)
            n0 = ((bid % XCD) * (N_BLOCKS // XCD) + bid // XCD) * TN
        else:
            n0 = fx.Index(fx.block_idx.x) * TN
        # interleaved: wave w takes chunks w, w + k_waves, ... of the split's K range, so the
        # waves of a workgroup read adjacent K chunks at each step
        k_wave = wid * KC if const_expr(INTERLEAVE) else wid * KS
        if const_expr(S > 1):
            k0 = s_id * KSPLIT + k_wave
        else:
            k0 = k_wave

        b_rsrc = create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(B)) + fx.Int64(n0) * (k * 2),
            num_records_bytes=TN * k * 2,
        )

        buf_i64 = fx.Int64(fx.ptrtoint(buf_ptr))
        wave_off = rocdl.readfirstlane(
            FT.i64, fx.Int64(wid * (WAVE_ELEMS * 2)).ir_value()
        )
        wave_lds = get_element_ptr(
            create_llvm_ptr(buf_i64, fx.AddressSpace.Shared), wave_off
        )

        def chunk0_offset(i):
            p = lane + i * WAVE_SIZE
            r = p // CPR
            c = swz(r, p % CPR)
            if const_expr(i < A_INSTS):
                g = (r * k + k0 + c * DMA_VEC) * 2
            else:
                g = ((r - TA) * k + k0 + c * DMA_VEC) * 2
            return fx.Int32(g)

        vofs = [None] * IPC
        chunk_soff = [fx.Int32(j * KSTEP * 2) for j in range_constexpr(CHUNKS)]

        def issue_chunk(j):
            stage = j % ST
            for i in range_constexpr(IPC):
                if const_expr(A_LIVE <= i < A_INSTS):
                    continue
                lds_p = get_element_ptr(
                    wave_lds,
                    static_byte_offset=stage * STAGE_ELEMS * 2 + i * WAVE_SIZE * 16,
                )
                rsrc = a_rsrc if const_expr(i < A_INSTS) else b_rsrc
                cpol = "" if const_expr(i < A_INSTS) else " nt"
                if const_expr(vofs[i] is None):
                    vofs[i] = chunk0_offset(i)
                # inline asm keeps the compiler from draining vmcnt before every ring ds_read;
                # ordering is done by the explicit s_waitcnt vmcnt(N) in the K loop
                llvm.InlineAsmOp(
                    None,
                    [lds_p, vofs[i].ir_value(), rsrc, chunk_soff[j].ir_value()],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen" + cpol + " lds",
                    "s,v,s,s",
                    has_side_effects=True,
                )
                if const_expr(j == 0):
                    rocdl.sched_barrier(0)

        def read_frag(stage, row, s):
            c = s * 4 + lg
            slot = row * CPR + swz(row, c)
            return fx.ptr_load(
                buf_ptr
                + fx.Int64(wid * WAVE_ELEMS + (stage * STAGE_ELEMS) + slot * DMA_VEC),
                result_type=fx.Vector.make_type(DMA_VEC, fx.BFloat16),
            )

        def prologue():
            for j in range_constexpr(ST):
                issue_chunk(j)
            rocdl.sched_barrier(0)

        def read_chunk(stage):
            frags = []
            for s in range_constexpr(STEPS):
                a_fr = [read_frag(stage, ln + mf * 16, s) for mf in range_constexpr(MF_LIVE)]
                b_fr = [
                    read_frag(stage, ln + (TA + nf * 16), s)
                    for nf in range_constexpr(NF)
                ]
                frags.append((a_fr, b_fr))
            return frags

        def wait_vm(younger):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({younger * ISSUED})", "", has_side_effects=True
            )

        def wait_lgkm():
            llvm.InlineAsmOp(None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True)

        accs = [[acc_init] * NF for _ in range_constexpr(MF)]

        def mma_chunk(frags):
            for s in range_constexpr(STEPS):
                a_fr, b_fr = frags[s]
                for mf in range_constexpr(MF_LIVE):
                    for nf in range_constexpr(NF):
                        if const_expr(SWAPPED):
                            accs[mf][nf] = mfma(b_fr[nf], a_fr[mf], accs[mf][nf])
                        else:
                            accs[mf][nf] = mfma(a_fr[mf], b_fr[nf], accs[mf][nf])

        def k_loop():
            for j in range_constexpr(CHUNKS):
                stage = j % ST
                younger = min(CHUNKS, j + ST) - 1 - j
                wait_vm(younger)
                rocdl.sched_barrier(0)
                frags = read_chunk(stage)
                if const_expr(j + ST < CHUNKS):
                    wait_lgkm()
                    issue_chunk(j + ST)
                rocdl.sched_barrier(0)
                mma_chunk(frags)
                rocdl.sched_barrier(0)

        red_wave0 = wid * (WAVE_ELEMS // 2)
        if const_expr(SWAPPED):
            prologue()
            k_loop()
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    if const_expr(nf * 16 < TN):
                        fx.ptr_store(
                            accs[mf][nf],
                            red_ptr
                            + fx.Int64(
                                red_wave0 + (mf * NF + nf) * (WAVE_SIZE * 4) + lane * 4
                            ),
                        )
            gpu.barrier()
            for base in range_constexpr(0, EPI_SLOTS, BLOCK_THREADS):
                sl = tid + base
                mf_s = sl // ((TN // 4) * 16)
                rem = sl % ((TN // 4) * 16)
                cg = rem // 16
                rr = rem % 16

                def reduce_store(mf_s, cg, rr):
                    src = (mf_s * NF + cg // 4) * (WAVE_SIZE * 4) + (
                        (cg % 4) * 16 + rr
                    ) * 4
                    tot = None
                    for w in range_constexpr(K_WAVES):
                        v = fx.ptr_load(
                            red_ptr + fx.Int64(src + w * (WAVE_ELEMS // 2)),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                        tot = v if const_expr(w == 0) else tot + v
                    out_v = tot.to(fx.BFloat16)
                    c_off = fx.Int32((mf_s * 16 + rr) * n + n0 + cg * 4)
                    buffer_store(out_v, c_rsrc, c_off)

                if const_expr(base + BLOCK_THREADS <= EPI_SLOTS):
                    reduce_store(mf_s, cg, rr)
                else:
                    if sl < EPI_SLOTS:
                        reduce_store(mf_s, cg, rr)
            return

        def loop_and_store():
            prologue()
            k_loop()
            for mf in range_constexpr(MF):
                for nf in range_constexpr(NF):
                    acc_v = fx.Vector(accs[mf][nf])
                    for i in range_constexpr(4):
                        row = lg * 4 + (mf * 16 + i)
                        col = ln + nf * 16
                        fx.ptr_store(
                            acc_v[i], red_ptr + fx.Int64(red_wave0 + row * TNR + col)
                        )

        if const_expr(HW > 0):
            # wave-uniform: only the K_WAVES loop waves run the K loop; no barrier inside
            wid_s = fx.Int32(rocdl.readfirstlane(FT.i32, fx.Int32(wid).ir_value()))
            if wid_s < K_WAVES:
                loop_and_store()
        else:
            loop_and_store()
        gpu.barrier()

        # epilogue slots: one 8-column vector of the tile each, BLOCK_THREADS at a time
        EPI_ITERS = (OUT_VECS + BLOCK_THREADS - 1) // BLOCK_THREADS
        FULL = OUT_VECS % BLOCK_THREADS == 0

        def slot_rc(it):
            e = tid + it * BLOCK_THREADS
            return e, e // VEC_PER_ROW, (e % VEC_PER_ROW) * DMA_VEC

        def wave_sum(r, c):
            rc_off = r * TNR + c
            tot = None
            for w in range_constexpr(K_WAVES):
                v = fx.ptr_load(
                    red_ptr + fx.Int64(rc_off + w * (WAVE_ELEMS // 2)),
                    result_type=fx.Vector.make_type(DMA_VEC, fx.Float32),
                )
                tot = v if const_expr(w == 0) else tot + v
            return tot

        def each_slot(body):
            for it in range_constexpr(EPI_ITERS):
                e, r, c = slot_rc(it)
                if const_expr(FULL):
                    body(e, r, c)
                else:
                    if e < OUT_VECS:
                        body(e, r, c)

        def store_out(r, c, tot):
            buffer_store(tot.to(fx.BFloat16), c_rsrc, fx.Int32(r * n + n0 + c))

        if const_expr(S == 1):
            each_slot(lambda e, r, c: store_out(r, c, wave_sum(r, c)))
            return

        # split-K fold, per output vector. Every split writes its partial through to memory in
        # chunks that each carry this launch's 32-bit tag, waits until memory has
        # acknowledged them, then reads the S splits' chunks of the same vector. A split that
        # finds every chunk tagged sums the S partials in split order and writes the vector. The
        # split whose stores landed last always finds all of them; any other split that does
        # writes the same bytes. No workgroup waits for another, and chunks left by any earlier
        # launch carry another tag.
        w_base = fx.Int64(ptrtoint(W))
        tile64 = fx.Int64(tile)
        part_base = w_base + tile64 * PART_TILE_BYTES
        part_rsrc = create_buffer_resource_from_addr(part_base, num_records_bytes=PART_TILE_BYTES)
        # aux 16 = sc1 (device scope): the splits of a tile run on different XCDs, whose L2s are
        # not coherent with each other, so stores write through and loads read past L2
        SC1 = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 16)
        AUX0 = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
        i32x4 = fx.Vector.make_type(4, fx.Int32)
        i32x2 = fx.Vector.make_type(2, fx.Int32)
        i64 = ir.IntegerType.get_signless(64)
        did = fx.Int64(llvm.call_intrinsic(i64, "llvm.amdgcn.dispatch.id", [], [], []))
        qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = fx.Int64(llvm.PtrToIntOp(i64, qp).result)
        # odd multiplier: distinct dispatch ids of one queue give distinct low 32 bits
        tag = fx.Int32((did ^ (qpi >> 6)) * fx.Int64(-7046029254386353131))
        if const_expr(PACKED):
            # a split's partial of a vector is its 8 sums in block floating point: one shared 8-bit
            # exponent and 8 biased integer fields of 11, 11, 10 | 11, 11, 10 | 12, 12 bits in three
            # words, published with this launch's tag as one 16-byte chunk {w0, w1, w2, tag}
            P_SPLIT = FOLD_VECS * 16
            # an offset past every buffer: its loads read 0 and its stores are dropped
            SENT = 0x7FFF0000
            s_i32 = fx.Int32(s_id)
            # partner split p is read through a descriptor of size 0 when p is this split: its own
            # partial comes from registers
            part_p = []
            for p in range_constexpr(S):
                nrec = (s_i32 == p).select(fx.Int64(0), fx.Int64(PART_TILE_BYTES))
                part_p.append(create_buffer_resource_from_addr(part_base, num_records_bytes=nrec))

            passes = []
            for it in range_constexpr((FOLD_VECS + BLOCK_THREADS - 1) // BLOCK_THREADS):
                e = tid + it * BLOCK_THREADS
                if const_expr((it + 1) * BLOCK_THREADS <= FOLD_VECS):
                    valid = None
                    e_c = e
                    vo = fx.Int32(e * 16)
                else:
                    e32 = fx.Int32(e)
                    valid = e32 < FOLD_VECS
                    e_c = fx.Index(valid.select(e32, fx.Int32(FOLD_VECS - 1)))
                    vo = valid.select(e32 * 16, fx.Int32(SENT))
                r = e_c // VEC_PER_ROW
                c = (e_c % VEC_PER_ROW) * DMA_VEC
                passes.append((valid, r, c, vo))

            def enc_scale(emax, width):
                # 2^(width - 1 - (emax - 126)): |v| < 2^(emax - 126) maps below 2^(width - 1)
                return ((fx.Int32(252 + width) - emax) << 23).bitcast(fx.Float32)

            def dec_scale(emax, width):
                return ((emax + fx.Int32(2 - width)) << 23).bitcast(fx.Float32)

            magic_f = fx.Float32(12582912.0)  # 1.5 * 2^23: adding it rounds to an integer, RNE
            own = []
            for valid, r, c, vo in passes:
                tot = fx.Vector(wave_sum(r, c))
                vals = [tot[i] for i in range_constexpr(DMA_VEC)]
                mx = None
                for i in range_constexpr(DMA_VEC):
                    a = vals[i].bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)
                    mx = a if const_expr(mx is None) else (a > mx).select(a, mx)
                emax = mx >> 23
                emax = (emax < 16).select(fx.Int32(16), emax)
                scales = {wd: enc_scale(emax, wd) for wd in (10, 11, 12)}
                words = [None, None, None]
                for i in range_constexpr(DMA_VEC):
                    wi, off, wd = _FIELDS[i]
                    x = vals[i] * scales[wd] + magic_f
                    u = x.bitcast(fx.Int32) - fx.Int32(0x4B400000 - (1 << (wd - 1)))
                    top = fx.Int32((1 << wd) - 1)
                    u = (u > top).select(top, u)
                    f = u << off if const_expr(off) else u
                    words[wi] = f if const_expr(words[wi] is None) else (words[wi] | f)
                words[2] = words[2] | (emax << 24)
                own.append(words)
                fx.rocdl.raw_ptr_buffer_store(
                    fx.Vector.from_elements([words[0], words[1], words[2], tag], fx.Int32).ir_value(),
                    part_rsrc, vo.ir_value(), fx.Int32(s_i32 * P_SPLIT).ir_value(), aux=SC1,
                )
            # this thread's chunks are acknowledged by memory before any split's chunks are read
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
            loaded = []
            for valid, r, c, vo in passes:
                row = []
                for p in range_constexpr(S):
                    ca = fx.Vector(
                        fx.rocdl.raw_ptr_buffer_load(
                            i32x4, part_p[p], vo.ir_value(), fx.Int32(p * P_SPLIT).ir_value(),
                            aux=SC1,
                        ),
                        (4,),
                        fx.Int32,
                    )
                    row.append(ca)
                    # keeps the loads in consumption order, so each wait leaves the later ones open
                    rocdl.sched_barrier(0)
                loaded.append(row)
            # every partner load is in flight before the first one is consumed: each loaded vector
            # passes, right before it is consumed, through an ordered identity asm statement that
            # no load moves past, so a partner is decoded while the later ones are still in flight
            for (valid, r, c, vo), w_own, row in zip(passes, own, loaded):
                seen = valid
                acc = [None] * DMA_VEC
                for p in range_constexpr(S):
                    (ca,), acc_t = _tie([row[p]], [] if const_expr(p == 0) else acc)
                    if const_expr(p > 0):
                        acc = acc_t
                    is_own = s_i32 == p
                    ok = is_own | (ca[3] == tag)
                    seen = ok if const_expr(seen is None) else (seen & ok)
                    ws = [is_own.select(w_own[i], ca[i]) for i in range_constexpr(3)]
                    e_p = (ws[2] >> 24) & fx.Int32(0xFF)
                    dscale = {wd: dec_scale(e_p, wd) for wd in (10, 11, 12)}
                    for i in range_constexpr(DMA_VEC):
                        wi, off, wd = _FIELDS[i]
                        u = (ws[wi] >> off) if const_expr(off) else ws[wi]
                        u = u & fx.Int32((1 << wd) - 1)
                        q = (u | fx.Int32(0x4B000000)).bitcast(fx.Float32) - fx.Float32(
                            float(8388608 + (1 << (wd - 1)))
                        )
                        v = q * dscale[wd]
                        acc[i] = v if const_expr(p == 0) else acc[i] + v
                    rocdl.sched_barrier(0)
                out_v = fx.Vector.from_elements(acc, fx.Float32).to(fx.BFloat16)
                o_off = seen.select(fx.Int32((r * n + n0 + c) * 2), fx.Int32(SENT))
                fx.rocdl.raw_ptr_buffer_store(
                    out_v.ir_value(), c_rsrc, o_off.ir_value(), fx.Int32(0).ir_value(), aux=AUX0
                )
            return

        if const_expr(HALF):
            # unit u = 2 * vector + h holds columns 4h..4h+3 of the vector: {w0, w1, tag, tag}
            UNITS = FOLD_VECS * 2
            U_SPLIT = UNITS * 16
            SENT = 0x7FFF0000
            s_i32 = fx.Int32(s_id)
            part_p = []
            for p in range_constexpr(S):
                nrec = (s_i32 == p).select(fx.Int64(0), fx.Int64(PART_TILE_BYTES))
                part_p.append(create_buffer_resource_from_addr(part_base, num_records_bytes=nrec))
            passes = []
            for it in range_constexpr((UNITS + BLOCK_THREADS - 1) // BLOCK_THREADS):
                u = tid + it * BLOCK_THREADS
                if const_expr((it + 1) * BLOCK_THREADS <= UNITS):
                    valid = None
                    u_c = u
                    vo = fx.Int32(u * 16)
                else:
                    u32 = fx.Int32(u)
                    valid = u32 < UNITS
                    u_c = fx.Index(valid.select(u32, fx.Int32(UNITS - 1)))
                    vo = valid.select(u32 * 16, fx.Int32(SENT))
                e_u = u_c // 2
                r = e_u // VEC_PER_ROW
                c = (e_u % VEC_PER_ROW) * DMA_VEC + (u_c % 2) * 4
                passes.append((valid, r, c, vo))

            def wave_sum4(r, c):
                rc_off = r * TNR + c
                tot = None
                for w in range_constexpr(K_WAVES):
                    v = fx.ptr_load(
                        red_ptr + fx.Int64(rc_off + w * (WAVE_ELEMS // 2)),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                    tot = v if const_expr(w == 0) else tot + v
                return tot

            own = []
            for valid, r, c, vo in passes:
                words = fx.Vector(wave_sum4(r, c).to(fx.BFloat16)).bitcast(fx.Int32)
                w = [words[i] for i in range_constexpr(2)]
                own.append(w)
                fx.rocdl.raw_ptr_buffer_store(
                    fx.Vector.from_elements([w[0], w[1], tag, tag], fx.Int32).ir_value(),
                    part_rsrc, vo.ir_value(), fx.Int32(s_i32 * U_SPLIT).ir_value(), aux=SC1,
                )
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
            loaded = []
            for valid, r, c, vo in passes:
                row = []
                for p in range_constexpr(S):
                    ca = fx.Vector(
                        fx.rocdl.raw_ptr_buffer_load(
                            i32x4, part_p[p], vo.ir_value(), fx.Int32(p * U_SPLIT).ir_value(),
                            aux=SC1,
                        ),
                        (4,),
                        fx.Int32,
                    )
                    row.append(ca)
                    rocdl.sched_barrier(0)
                loaded.append(row)
            hi_mask = fx.Int32(-65536)
            for (valid, r, c, vo), w_own, row in zip(passes, own, loaded):
                seen = valid
                vals = [None] * 4
                for p in range_constexpr(S):
                    (ca,), vals_t = _tie([row[p]], [] if const_expr(p == 0) else vals)
                    if const_expr(p > 0):
                        vals = vals_t
                    is_own = s_i32 == p
                    ok = is_own | (ca[2] == tag)
                    seen = ok if const_expr(seen is None) else (seen & ok)
                    for i in range_constexpr(2):
                        wv = is_own.select(w_own[i], ca[i])
                        lo = (wv << 16).bitcast(fx.Float32)
                        hi = (wv & hi_mask).bitcast(fx.Float32)
                        vals[2 * i] = lo if const_expr(p == 0) else vals[2 * i] + lo
                        vals[2 * i + 1] = hi if const_expr(p == 0) else vals[2 * i + 1] + hi
                    rocdl.sched_barrier(0)
                out_v = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
                o_off = seen.select(fx.Int32((r * n + n0 + c) * 2), fx.Int32(SENT))
                fx.rocdl.raw_ptr_buffer_store(
                    out_v.ir_value(), c_rsrc, o_off.ir_value(), fx.Int32(0).ir_value(), aux=AUX0
                )
            return

        # a split's partial of a vector is its 8 sums rounded to bf16 (4 words w0..w3), published
        # as chunk A = {w0, w1, w2, tag} (16 B) and chunk B = {w3, tag} (8 B), each one store
        A_SPLIT = FOLD_VECS * 16
        B_SPLIT = FOLD_VECS * 8
        B_BASE = S * A_SPLIT
        # an offset past every buffer: its loads read 0 and its stores are dropped
        SENT = 0x7FFF0000
        s_i32 = fx.Int32(s_id)
        # partner split p is read through a descriptor of size 0 when p is this split: its own
        # partial comes from registers
        part_p = []
        for p in range_constexpr(S):
            nrec = (s_i32 == p).select(fx.Int64(0), fx.Int64(PART_TILE_BYTES))
            part_p.append(create_buffer_resource_from_addr(part_base, num_records_bytes=nrec))

        passes = []
        for it in range_constexpr((FOLD_VECS + BLOCK_THREADS - 1) // BLOCK_THREADS):
            e = tid + it * BLOCK_THREADS
            if const_expr((it + 1) * BLOCK_THREADS <= FOLD_VECS):
                valid = None
                e_c = e
                vo_a = fx.Int32(e * 16)
                vo_b = fx.Int32(e * 8)
            else:
                e32 = fx.Int32(e)
                valid = e32 < FOLD_VECS
                e_c = fx.Index(valid.select(e32, fx.Int32(FOLD_VECS - 1)))
                vo_a = valid.select(e32 * 16, fx.Int32(SENT))
                vo_b = valid.select(e32 * 8, fx.Int32(SENT))
            r = e_c // VEC_PER_ROW
            c = (e_c % VEC_PER_ROW) * DMA_VEC
            passes.append((valid, r, c, vo_a, vo_b))

        own = []
        for valid, r, c, vo_a, vo_b in passes:
            words = fx.Vector(wave_sum(r, c).to(fx.BFloat16)).bitcast(fx.Int32)
            w = [words[i] for i in range_constexpr(4)]
            own.append(w)
            fx.rocdl.raw_ptr_buffer_store(
                fx.Vector.from_elements([w[0], w[1], w[2], tag], fx.Int32).ir_value(),
                part_rsrc, vo_a.ir_value(), fx.Int32(s_i32 * A_SPLIT).ir_value(), aux=SC1,
            )
            fx.rocdl.raw_ptr_buffer_store(
                fx.Vector.from_elements([w[3], tag], fx.Int32).ir_value(),
                part_rsrc, vo_b.ir_value(), fx.Int32(s_i32 * B_SPLIT + B_BASE).ir_value(),
                aux=SC1,
            )
        # this thread's chunks are acknowledged by memory before any split's chunks are read
        llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
        loaded = []
        for valid, r, c, vo_a, vo_b in passes:
            row = []
            for p in range_constexpr(S):
                ca = fx.Vector(
                    fx.rocdl.raw_ptr_buffer_load(
                        i32x4, part_p[p], vo_a.ir_value(), fx.Int32(p * A_SPLIT).ir_value(),
                        aux=SC1,
                    ),
                    (4,),
                    fx.Int32,
                )
                cb = fx.Vector(
                    fx.rocdl.raw_ptr_buffer_load(
                        i32x2, part_p[p], vo_b.ir_value(),
                        fx.Int32(B_BASE + p * B_SPLIT).ir_value(), aux=SC1,
                    ),
                    (2,),
                    fx.Int32,
                )
                row.append((ca, cb))
                rocdl.sched_barrier(0)
            loaded.append(row)

        # every partner load is in flight before the first one is consumed; each is consumed
        # right after its own wait, while the later ones are still in flight
        hi_mask = fx.Int32(-65536)
        for (valid, r, c, vo_a, vo_b), w_own, row in zip(passes, own, loaded):
            seen = valid
            vals = [None] * DMA_VEC
            for p in range_constexpr(S):
                (ca, cb), vals_t = _tie([row[p][0], row[p][1]], [] if const_expr(p == 0) else vals)
                if const_expr(p > 0):
                    vals = vals_t
                is_own = s_i32 == p
                ok = is_own | ((ca[3] == tag) & (cb[1] == tag))
                seen = ok if const_expr(seen is None) else (seen & ok)
                ws = [is_own.select(w_own[i], ca[i]) for i in range_constexpr(3)]
                ws.append(is_own.select(w_own[3], cb[0]))
                for i in range_constexpr(4):
                    lo = (ws[i] << 16).bitcast(fx.Float32)
                    hi = (ws[i] & hi_mask).bitcast(fx.Float32)
                    vals[2 * i] = lo if const_expr(p == 0) else vals[2 * i] + lo
                    vals[2 * i + 1] = hi if const_expr(p == 0) else vals[2 * i + 1] + hi
                rocdl.sched_barrier(0)
            out_v = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
            o_off = seen.select(fx.Int32((r * n + n0 + c) * 2), fx.Int32(SENT))
            fx.rocdl.raw_ptr_buffer_store(
                out_v.ir_value(), c_rsrc, o_off.ir_value(), fx.Int32(0).ir_value(), aux=AUX0
            )

    @flyc.jit
    def launch_skinny_kernel(
        C: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        W: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        skinny_kernel._func.__name__ = KERNEL_NAME
        skinny_kernel(C, A, B, W, m).launch(
            grid=(GRID, 1, 1) if const_expr(S > 1) else (N_BLOCKS, M_BLOCKS, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    # the ring-fill DMAs need the kernel args; preloaded into SGPRs they skip the kernarg load
    launch_skinny_kernel.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 32,
        },
    }
    return launch_skinny_kernel


N = 896
K = 7168

# m -> (block_m, block_n, block_k, stages, k_waves, k_splits, packed partials, wave-interleaved
# K chunks, half-vector partials, helper waves), raced on the AKLR graph clock
_CONFIGS = {
    1: (4, 4, 128, 8, 4, 1, False, True, False, 0),
    2: (4, 4, 128, 8, 4, 1, False, True, False, 0),
    4: (4, 4, 128, 8, 4, 1, False, True, False, 0),
    8: (32, 32, 64, 8, 1, 8, False, False, True, 0),
    16: (32, 32, 64, 8, 1, 8, False, False, True, 1),
    32: (32, 32, 64, 4, 2, 8, False, False, True, 2),
    64: (32, 32, 128, 2, 2, 4, False, True, True, 2),
    128: (32, 56, 64, 3, 4, 4, False, True, True, 3),
    256: (64, 56, 64, 2, 4, 4, False, True, False, 0),
}

# check variant: every M from 8 up runs the configuration tuned for m=64
for _m in (8, 16, 32): _CONFIGS[_m] = _CONFIGS[64]


def _config(m):
    if m in _CONFIGS:
        return _CONFIGS[m]
    for key in sorted(_CONFIGS):
        if m <= key:
            return _CONFIGS[key]
    return _CONFIGS[256]


@functools.cache
def _compiled(m):
    block_m, block_n, block_k, stages, k_waves, k_splits, packed, interleave, half, hw = _config(m)
    if m <= block_m:
        m_blocks = 1
    else:
        m_blocks = -(-m // block_m)
    fold_rows = m if k_splits > 1 and m_blocks == 1 and m < block_m else 0
    launch = build_skinny(
        N, K, block_m, block_n, block_k, stages, k_waves, m_blocks, k_splits=k_splits,
        fold_rows=fold_rows, packed=packed, interleave=interleave, half=half, helper_waves=hw,
    )
    if k_splits == 1:
        return launch, 0
    tiles = m_blocks * (N // block_n)
    mf = (block_m + 15) // 16
    scratch_bytes = tiles * k_splits * ((fold_rows or mf * 16) * (block_n // 8) * _part_bytes(packed, half))
    return launch, scratch_bytes


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def run(*, a, b, trans_b, bias, out_dtype, out):
    m = a.shape[0]
    launch, scratch_bytes = _compiled(m)
    if scratch_bytes:
        work = torch.empty(scratch_bytes, dtype=torch.uint8, device=a.device)
    else:
        work = out
    launch(_ptr(out), _ptr(a), _ptr(b), _ptr(work), m, fx.Stream(torch.cuda.current_stream()))
