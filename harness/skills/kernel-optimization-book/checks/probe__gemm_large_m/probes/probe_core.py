"""Probe kernels for the bf16 GEMM out = a @ b.T (a: m x k, b: n x k, out: m x n, all bf16): each does one part of a
call's work and nothing else. One builder, a compile-time mode; every workgroup has W waves of 64 lanes.

  launch     G workgroups, lane 0 of each stores one dword; ``kernels`` launches in the call
  read       every byte of a and b read once with buffer_load_dwordx4 into registers, G workgroups, the W*G waves
             each taking a contiguous run of 1 KB chunks (a then b), D loads per wave in flight (loop-carried
             prefetch); the words are XORed and stored only if the XOR equals a magic value (never true)
  dma        the same bytes by buffer_load_dwordx4 ... lds (DMA into a per-wave LDS ring), at most 2D in flight
  tileread   the traffic of a tiled kernel without its MFMAs: one workgroup per BM x BN output tile (the real
             kernel's grid), walking K in 64-wide steps; each step loads the tile's BM x 64 slice of a and BN x 64
             slice of b (128 B per row, 8 rows per 1 KB wave load), split over the W waves, one step ahead in
             flight (double-buffered registers). Mostly L2 hits: a panel is shared by the tiles of a tile row.
  compute    the call's MFMAs (v_mfma_f32_16x16x32_bf16) on register operands, no loads: per wave
             BM*BN*K / (16*16*32*W) MFMAs over the tile grid, 8 independent accumulators; operands are eight
             dwordx4 a lane loaded once from a (the call's own values), a different pair every MFMA (real=False:
             four constant bf16 patterns of magnitude < 2 hashed from the lane, rotated). With even=True the
             call's total MFMA count is spread evenly over G workgroups instead (no tile quantisation).
  readcompute  tileread and compute in one loop: each step's loaded words are the operands of that step's MFMAs
             (BM*BN*64/(16*16*32*W) a wave) while the next step's loads are in flight: a pipelined main loop
             without the LDS stage (operands straight from global loads, as a register-only GEMM would).
  write      the output's m*n*2 bytes stored with buffer_store_dwordx4 by G workgroups, nothing else.

The result of every reading mode feeds a store guarded by a compare against a magic value, so the compiler keeps the
work (checked on the final ISA: counts of buffer_load_dwordx4 and v_mfma in FLYDSL_DUMP_IR output, see probe.py
--isa)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
CHUNK = WARP * 16
OOB = 0x7FFF0000
MAGIC = 0x1234567
BK = 64
NACC = 8
MFMA_FLOP = 2 * 16 * 16 * 32
_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


def _gep(base_ptr, static_byte_offset):
    base_ptr = as_ir_value(base_ptr)
    return llvm.GEPOp(base_ptr.type, base_ptr, [], [int(static_byte_offset)], T.i8, None).result


@functools.lru_cache(maxsize=None)
def build(mode, W, D, BM=64, BN=64, real=True):
    THREADS = W * WARP
    LA = max(1, BM // 8 // W)  # 1 KB loads of a per wave per K step (tile modes)
    LB = max(1, BN // 8 // W)
    MF = max(1, BM * BN * BK // (16 * 16 * 32) // W)  # MFMAs per wave per K step

    @fx.struct
    class Ring:
        buf: fx.Array[fx.BFloat16, max(1, W * 2 * D * CHUNK // 2), 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def probe(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, N0: fx.Int32, N1: fx.Int32, KA: fx.Int32, KB: fx.Int32,
              NBN: fx.Int32, KROW: fx.Int32, STEPS: fx.Int32):
        Ab = fx.rocdl.make_buffer_tensor(A, max_size=False)
        ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        Bb = fx.rocdl.make_buffer_tensor(B, max_size=False)
        br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        Cb = fx.rocdl.make_buffer_tensor(C, max_size=False)
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        zero = arith.constant(0, type=T.i32)
        tid = fx.thread_idx.x
        lane = tid % WARP
        wid = tid // WARP
        pid = fx.block_idx.x
        lane_off = fx.Int32(lane * 16)
        q = fx.Int32(pid * W + wid)  # global wave index

        def sel(cond, a, b):
            return fx.Int32(std_arith.SelectOp(as_ir_value(cond), as_ir_value(fx.Int32(a)),
                                               as_ir_value(fx.Int32(b))).result)

        def load(rsrc, off):
            return rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), as_ir_value(rsrc), as_ir_value(off), zero)

        def magic_store(word):
            hit = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(word),
                                   as_ir_value(arith.constant(MAGIC, type=T.i32))).result
            if hit:
                rocdl.raw_ptr_buffer_store(as_ir_value(word), as_ir_value(cr), as_ir_value(lane_off), zero)

        def xor4(x, v):
            for k in range_constexpr(4):
                x = std_arith.XOrIOp(as_ir_value(x), vector.extract(as_ir_value(v), static_position=[k],
                                                                     dynamic_position=[])).result
            return x

        def bf(v):
            return vector.BitCastOp(T.bf16x8, as_ir_value(v)).result

        def mfma(a, b, c):
            return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [b, a, c, 0, 0, 0])

        def fold(accs):
            s = accs[0]
            for j in range_constexpr(1, len(accs)):
                s = arith.addf(as_ir_value(s), as_ir_value(accs[j]))
            return llvm.BitcastOp(T.i32, vector.extract(as_ir_value(s), static_position=[0],
                                                        dynamic_position=[])).result

        def seeds():
            out = []
            for j in range_constexpr(4):
                h = fx.Int32((tid + 1) * (0x9E3779B1 + 2 * j) + pid * 0x85EBCA6B)
                h = std_arith.AndIOp(as_ir_value(h), as_ir_value(arith.constant(0x3FBF3FBF - 2**32, type=T.i32))).result
                out.append(bf(vector.FromElementsOp(T.vec(4, T.i32), [h] * 4).result))
            return out

        if const_expr(mode == "launch"):
            if tid == 0:
                rocdl.raw_ptr_buffer_store(as_ir_value(fx.Int32(pid)), as_ir_value(cr),
                                           as_ir_value(fx.Int32(pid * 4)), zero)

        if const_expr(mode == "write"):
            # N0 iterations of D chunks per wave, the waves' runs contiguous; past KA chunks: dropped
            v = vector.FromElementsOp(T.vec(4, T.i32), [as_ir_value(q)] * 4).result
            start = q * N0 * D
            for it, st in range(0, N0, 1, init=[fx.Int32(0)]):
                for d in range_constexpr(D):
                    local = start + fx.Int32(it) * D + d
                    ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(fx.Int32(local)),
                                          as_ir_value(KA)).result
                    off = sel(ok, local * CHUNK + lane_off, OOB)
                    rocdl.raw_ptr_buffer_store(as_ir_value(v), as_ir_value(cr), as_ir_value(off), zero)
                res = yield [st[0]]

        if const_expr(mode == "read"):
            def stream(rsrc, n, kc, x):
                first_l = q * n * D

                def off_of(it, d):
                    local = first_l + it * D + d
                    ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(fx.Int32(local)),
                                          as_ir_value(kc)).result
                    return sel(ok, local * CHUNK + lane_off, OOB)

                first = [load(rsrc, off_of(fx.Int32(0), d)) for d in range_constexpr(D)]
                for it, st in range(0, n, 1, init=[x] + first):
                    xx = st[0]
                    pend = st[1:1 + D]
                    nxt = [load(rsrc, off_of(fx.Int32(it) + 1, d)) for d in range_constexpr(D)]
                    for d in range_constexpr(D):
                        xx = xor4(xx, pend[d])
                    res = yield [xx] + nxt
                return res[0]

            x = as_ir_value(fx.Int32(pid * 977 + tid))
            x = stream(ar, N0, KA, x)
            x = stream(br, N1, KB, x)
            magic_store(x)

        if const_expr(mode == "dma"):
            lds = fx.SharedAllocator().allocate(Ring)
            lbase = fx.to_llvm_ptr(lds.buf.peek().ptr)

            def dma(rsrc, slot, off, pre):
                ptr = _gep(lbase, 0)
                woff = rocdl.readfirstlane(T.i32, as_ir_value(fx.Int32(wid * 2 * D * CHUNK + slot * CHUNK)))
                p = llvm.GEPOp(ptr.type, ptr, [woff], [-(2**31)], T.i8, None).result
                llvm.InlineAsmOp(None, [p, as_ir_value(off), as_ir_value(rsrc)],
                                 f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:0 lds",
                                 "s,v,s", has_side_effects=True)

            def dstream(rsrc, n, kc):
                for it, st in range(0, n, 1, init=[fx.Int32(0)]):
                    for d in range_constexpr(D):
                        local = q * n * D + fx.Int32(it) * D + d
                        ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(fx.Int32(local)),
                                              as_ir_value(kc)).result
                        off = sel(ok, local * CHUNK + lane_off, OOB)
                        dma(rsrc, d, off, f"s_waitcnt vmcnt({D})\n\t" if d == 0 else "")
                    res = yield [st[0]]

            dstream(ar, N0, KA)
            dstream(br, N1, KB)
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)

        if const_expr(mode == "compute"):
            # N0 iterations of D MFMAs a wave
            if const_expr(real):
                # eight operand vectors loaded once from a (the call's own bf16 values), a new pair every MFMA
                vals = [bf(load(ar, fx.Int32(((q % 64) * 8 + j) * CHUNK) + lane_off)) for j in range_constexpr(8)]
                ops = [vals[(3 * d) % 8] for d in range_constexpr(8)], [vals[(5 * d + 1) % 8] for d in range_constexpr(8)]
            else:
                s4 = seeds()
                ops = [s4[d % 4] for d in range_constexpr(8)], [s4[(d + 1) % 4] for d in range_constexpr(8)]
            accs0 = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NACC)]
            for it, st in range(0, N0, 1, init=accs0):
                acc = list(st)
                for d in range_constexpr(D):
                    acc[d % NACC] = mfma(ops[0][d % 8], ops[1][d % 8], acc[d % NACC])
                res = yield acc
            magic_store(fold(list(res)))

        if const_expr(mode in ("tileread", "readcompute")):
            # tile (tm, tn) = (pid // NBN, pid % NBN); a slice row is 128 B of a K step, 8 rows per 1 KB load.
            # KROW: bytes per row of a and b (k*2); STEPS: K steps of 64.
            tm = pid // NBN
            tn = pid % NBN
            r8 = fx.Int32(lane // 8)
            c16 = fx.Int32((lane % 8) * 16)

            def offs(step):
                o = []
                kb = fx.Int32(step) * 128 + c16
                kin = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(fx.Int32(step)),
                                       as_ir_value(STEPS)).result
                for j in range_constexpr(LA):
                    row = fx.Int32(tm * BM) + (wid * LA + j) * 8 + r8
                    ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(row), as_ir_value(N0)).result
                    ok = std_arith.AndIOp(ok, kin).result
                    o.append(("a", sel(ok, row * KROW + kb, OOB)))
                for j in range_constexpr(LB):
                    row = fx.Int32(tn * BN) + (wid * LB + j) * 8 + r8
                    ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(row), as_ir_value(N1)).result
                    ok = std_arith.AndIOp(ok, kin).result
                    o.append(("b", sel(ok, row * KROW + kb, OOB)))
                return o

            def loads(step):
                return [load(ar if w == "a" else br, off) for w, off in offs(step)]

            L = LA + LB
            x = as_ir_value(fx.Int32(pid * 977 + tid))
            first = loads(fx.Int32(0))
            if const_expr(mode == "tileread"):
                for it, st in range(0, STEPS, 1, init=[x] + first):
                    xx = st[0]
                    pend = st[1:]
                    nxt = loads(fx.Int32(it) + 1)
                    for d in range_constexpr(L):
                        xx = xor4(xx, pend[d])
                    res = yield [xx] + nxt
                magic_store(res[0])
            else:
                accs0 = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NACC)]
                for it, st in range(0, STEPS, 1, init=accs0 + first):
                    acc = list(st[:NACC])
                    pend = [bf(v) for v in st[NACC:]]
                    nxt = loads(fx.Int32(it) + 1)
                    for d in range_constexpr(MF):
                        acc[d % NACC] = mfma(pend[d % L], pend[(d + 1 + d // L) % L], acc[d % NACC])
                    res = yield acc + nxt
                magic_store(fold(list(res[:NACC])))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, N0: fx.Int32, N1: fx.Int32, KA: fx.Int32, KB: fx.Int32,
               NBN: fx.Int32, KROW: fx.Int32, STEPS: fx.Int32, G: fx.Int32, stream: fx.Stream):
        probe(A, B, C, N0, N1, KA, KB, NBN, KROW, STEPS).launch(grid=(G, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return flyc.compile[_HINTS](launch)


def _ceil(a, b):
    return -(-a // b)


_SCRATCH = {}


def _scratch(device, nbytes):
    buf = _SCRATCH.get(device)
    if buf is None or buf.numel() * 4 < nbytes:
        buf = torch.zeros(max(nbytes // 4, 1 << 16), dtype=torch.int32, device=device)
        _SCRATCH[device] = buf
    return buf


def tiles(m, n, BM, BN):
    return _ceil(m, BM) * _ceil(n, BN)


def mfma_count(m, n, k):
    return m * n * k // (16 * 16 * 32)


def runner(mode, G=256, W=4, D=4, BM=64, BN=64, even=False, kernels=1, real=True):
    """A ``run`` with the op's call. launch/read/dma/write/compute(even): G workgroups of W waves; tileread,
    readcompute, compute: one workgroup per BM x BN tile of out."""
    def run(*, a, b, out, **_):
        m, k = a.shape
        n = b.shape[0]
        stream = fx.Stream(torch.cuda.current_stream(a.device))
        av, bv = a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32)
        if mode == "launch":
            c = _scratch(a.device, 4 * G + 64)
            fn = build(mode, W, 1)
            for _ in range(kernels):
                fn(av, bv, c, 0, 0, 0, 0, 1, 0, 0, G, stream)
            return
        if mode == "write":
            nch = _ceil(out.numel() * 2, CHUNK)
            n0 = _ceil(nch, G * W * D)
            fn = build(mode, W, D)
            fn(av, bv, out.view(torch.int32), n0, 0, nch, 0, 1, 0, 0, G, stream)
            return
        c = _scratch(a.device, 4096)
        if mode in ("read", "dma"):
            ka, kb = a.numel() * 2 // CHUNK, b.numel() * 2 // CHUNK
            waves = G * W
            fn = build(mode, W, D)
            fn(av, bv, c, _ceil(_ceil(ka, waves), D), _ceil(_ceil(kb, waves), D), ka, kb, 1, 0, 0, G, stream)
            return
        if mode == "compute":
            if even:
                per = _ceil(mfma_count(m, n, k), G * W)
                g = G
            else:
                g = tiles(m, n, BM, BN)
                per = BM * BN * k // (16 * 16 * 32) // W
            fn = build(mode, W, D, real=real)
            fn(av, bv, c, _ceil(per, D), 0, 0, 0, 1, 0, 0, g, stream)
            return
        # tileread / readcompute
        fn = build(mode, W, D, BM, BN)
        g = tiles(m, n, BM, BN)
        fn(av, bv, c, m, n, 0, 0, _ceil(n, BN), k * 2, k // BK, g, stream)
    return run
