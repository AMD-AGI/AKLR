"""Probe kernels for the fused MoE (513 experts, top-k 11, model dim 4096, inter dim 512, fp4 weights with e8m0
scales): each does one part of the call's work and nothing else. One builder, a compile-time mode:

  launch    every workgroup's lane 0 stores one dword, nothing else
  read      the weights of every routed expert (w1, w1_scale, w2, w2_scale: the bytes the call must read) read once
            with buffer_load_dwordx4 into registers, D loads per wave in flight (a loop-carried prefetch of D x 1 KB
            per wave); the words are XORed and stored only if the XOR equals a magic value (never true; the
            compiler cannot know). An expert none of the tokens routes to reads nothing.
  dma       the same bytes by buffer_load_dwordx4 ... lds (DMA into a per-wave LDS ring), at most 2D in flight
  compute   the call's MFMAs on register operands: per routed expert one 16-row block (the expected count of a
            routed expert is 1.9-6.9 tokens at n_tokens 88-320), 2048 v_mfma_scale_f32_16x16x128_f8f6f4 (fp4) for
            the gate-up projection and 1024 for the down projection
  readmfma  read and compute in one loop: each loaded 1 KB weight fragment (16 B a lane, the fp4 B operand of one
            16x16x128 MFMA) is the operand of one MFMA while the next D fragments are in flight
  write     the output's n_tokens*4096*2 bytes stored with buffer_store_dwordx4, nothing else

Grid: S workgroups of W waves per expert (513*S workgroups; workgroup p does slice p % S of expert p // S); every
wave first decides from topk_ids (all n_tokens*11 ids, read from L2) whether its expert is routed, as the
delivered stage-1 kernels' workgroups do. Within an expert, the S*W waves take contiguous runs of 1 KB chunks
of each weight tensor; a chunk past the expert's end uses an out-of-range offset (no memory traffic)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
CHUNK = WARP * 16
OOB = 0x7FFF0000
MAGIC = 0x1234567
MFMA_PER_EXPERT = 3072  # (1024/16)*(4096/128) gate-up + (4096/16)*(512/128) down, one 16-row block
_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


def _gep(base_ptr, static_byte_offset):
    base_ptr = as_ir_value(base_ptr)
    return llvm.GEPOp(base_ptr.type, base_ptr, [], [int(static_byte_offset)], T.i8, None).result


@functools.lru_cache(maxsize=None)
def build(mode, W, D, segs, NI4=1, route=True, aux=0):
    """segs: which of (w1, w1_scale, w2, w2_scale) this launch reads (a tuple of 4 bools); NI4: dwordx4 loads of
    topk_ids a lane (ceil(n_tokens*topk/256)); route=False: every expert counts as routed (all 513 read); aux: the
    loads' cache policy (2: nontemporal, as the delivered kernels stream weights)."""
    THREADS = W * WARP
    NACC = 4

    @fx.struct
    class Ring:
        buf: fx.Array[fx.BFloat16, max(1, W * 2 * D * CHUNK // 2), 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def probe(X0: fx.Tensor, X1: fx.Tensor, X2: fx.Tensor, X3: fx.Tensor, IDS: fx.Tensor, C: fx.Tensor,
              NIDS: fx.Int32, NI: fx.Int32, S: fx.Int32,
              N0: fx.Int32, N1: fx.Int32, N2: fx.Int32, N3: fx.Int32,
              K0: fx.Int32, K1: fx.Int32, K2: fx.Int32, K3: fx.Int32):
        rs = []
        for X in (X0, X1, X2, X3):
            Xb = fx.rocdl.make_buffer_tensor(X, max_size=False)
            rs.append(fx.rocdl.get_buffer_rsrc(fx.get_iter(Xb)))
        Ib = fx.rocdl.make_buffer_tensor(IDS, max_size=False)
        ir_ = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ib))
        Cb = fx.rocdl.make_buffer_tensor(C, max_size=False)
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        zero = arith.constant(0, type=T.i32)
        tid = fx.thread_idx.x
        lane = tid % WARP
        wid = tid // WARP
        pid = fx.block_idx.x
        lane_off = fx.Int32(lane * 16)
        expert = fx.Int32(pid // S)
        q = fx.Int32((pid % S) * W + wid)  # the wave's index among its expert's S*W waves

        def sel(cond, a, b):
            return fx.Int32(std_arith.SelectOp(as_ir_value(cond), as_ir_value(fx.Int32(a)),
                                               as_ir_value(fx.Int32(b))).result)

        def load(rsrc, off):
            return rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), as_ir_value(rsrc), as_ir_value(off), zero, aux)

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

        def mfma(b, a, c):
            # fp4 x fp4 (cbsz = blgp = 4), unit e8m0 scales (127)
            return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                T.vec(4, T.f32), [a, b, c, 4, 4, 0, as_ir_value(fx.Int32(0x7F7F7F7F)), 0,
                                  as_ir_value(fx.Int32(0x7F7F7F7F))])

        def routed():
            # 1 when any of the n_tokens*topk ids is this workgroup's expert (wave-uniform, by ballot); the ids are
            # read with NI4 dwordx4 loads a lane, all issued before the first compare (one L2 round trip)
            if const_expr(not route):
                return std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(zero), as_ir_value(zero)).result
            loads = []
            for i in range_constexpr(NI4):
                idx = fx.Int32(i * 4 * WARP) + fx.Int32(lane) * 4
                ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(idx), as_ir_value(NIDS)).result
                loads.append((ok, rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), as_ir_value(ir_),
                                                            as_ir_value(sel(ok, idx * 4, OOB)), zero)))
            h = std_arith.CmpIOp(std_arith.CmpIPredicate.ne, as_ir_value(zero), as_ir_value(zero)).result
            for ok, v in loads:
                for k in range_constexpr(4):
                    e = vector.extract(as_ir_value(v), static_position=[k], dynamic_position=[])
                    eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, e, as_ir_value(expert)).result
                    h = std_arith.OrIOp(h, std_arith.AndIOp(eq, ok).result).result
            mask = rocdl.ballot(T.i64, h)
            return std_arith.CmpIOp(std_arith.CmpIPredicate.ne, mask,
                                    as_ir_value(arith.constant(0, type=T.i64))).result

        if const_expr(mode == "launch"):
            if tid == 0:
                rocdl.raw_ptr_buffer_store(as_ir_value(fx.Int32(pid)), as_ir_value(cr),
                                           as_ir_value(fx.Int32(pid * 4)), zero)

        if const_expr(mode == "write"):
            # S here is unused; N0 iterations of D chunks per wave, waves contiguous
            gw = fx.Int32(pid * W + wid)
            v = vector.FromElementsOp(T.vec(4, T.i32), [as_ir_value(gw)] * 4).result
            start = gw * N0 * D
            for it, st in range(0, N0, 1, init=[fx.Int32(0)]):
                for d in range_constexpr(D):
                    off = (start + fx.Int32(it) * D + d) * CHUNK + lane_off
                    rocdl.raw_ptr_buffer_store(as_ir_value(v), as_ir_value(cr), as_ir_value(off), zero)
                res = yield [st[0]]

        if const_expr(mode in ("read", "readmfma", "dma", "compute")):
            used = routed()
            Ns = [sel(used, n, 0) for n in (N0, N1, N2, N3)]
            Ks = (K0, K1, K2, K3)

        if const_expr(mode in ("read", "readmfma")):
            def stream(rsrc, n, kc, x, accs, use):
                # chunk (q*n + it)*D + d of this expert's kc chunks; past kc: out of range
                base = expert * kc
                first_l = q * n * D

                def off_of(it, d):
                    local = first_l + it * D + d
                    ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(fx.Int32(local)),
                                          as_ir_value(kc)).result
                    return sel(ok, (base + local) * CHUNK + lane_off, OOB)

                first = [load(rsrc, off_of(fx.Int32(0), d)) for d in range_constexpr(D)]
                init = [x] + first + accs
                for it, st in range(0, n, 1, init=init):
                    xx = st[0]
                    pend = st[1:1 + D]
                    acc = list(st[1 + D:])
                    nxt = [load(rsrc, off_of(fx.Int32(it) + 1, d)) for d in range_constexpr(D)]
                    for d in range_constexpr(D):
                        if const_expr(use is None):
                            xx = xor4(xx, pend[d])
                        else:
                            acc[d % NACC] = mfma(pend[d], use, acc[d % NACC])
                    res = yield [xx] + nxt + acc
                return res[0], list(res[1 + D:])

            x = as_ir_value(fx.Int32(pid * 977 + tid))
            if const_expr(mode == "read"):
                for j in range_constexpr(4):
                    if const_expr(segs[j]):
                        x, _ = stream(rs[j], Ns[j], Ks[j], x, [], None)
                magic_store(x)
            else:
                av = vector.FromElementsOp(T.vec(4, T.i32), [as_ir_value(x)] * 4).result
                accs = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NACC)]
                for j in range_constexpr(4):
                    if const_expr(segs[j]):
                        # weights (j 0, 2) feed MFMAs; their scales are only read (XOR)
                        if const_expr(j in (0, 2)):
                            x, accs = stream(rs[j], Ns[j], Ks[j], x, accs, av)
                        else:
                            x, _ = stream(rs[j], Ns[j], Ks[j], x, [], None)
                s = accs[0]
                for j in range_constexpr(1, NACC):
                    s = arith.addf(as_ir_value(s), as_ir_value(accs[j]))
                w = llvm.BitcastOp(T.i32, vector.extract(as_ir_value(s), static_position=[0],
                                                         dynamic_position=[])).result
                w = std_arith.XOrIOp(as_ir_value(w), as_ir_value(x)).result
                magic_store(w)

        if const_expr(mode == "compute"):
            # N0 iterations of D MFMAs a wave (0 when the expert is not routed)
            seed = vector.FromElementsOp(T.vec(4, T.i32), [as_ir_value(fx.Int32(pid * 977 + lane))] * 4).result
            accs0 = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NACC)]
            for it, st in range(0, Ns[0], 1, init=accs0):
                acc = list(st)
                for d in range_constexpr(D):
                    acc[d % NACC] = mfma(seed, seed, acc[d % NACC])
                res = yield acc
            s = res[0]
            for j in range_constexpr(1, NACC):
                s = arith.addf(as_ir_value(s), as_ir_value(res[j]))
            w = llvm.BitcastOp(T.i32, vector.extract(as_ir_value(s), static_position=[0], dynamic_position=[])).result
            magic_store(w)

        if const_expr(mode == "dma"):
            lds = fx.SharedAllocator().allocate(Ring)
            lbase = fx.to_llvm_ptr(lds.buf.peek().ptr)

            def dma(rsrc, slot, off, pre):
                ptr = _gep(lbase, 0)
                woff = rocdl.readfirstlane(T.i32, as_ir_value(fx.Int32(wid * 2 * D * CHUNK + slot * CHUNK)))
                p = llvm.GEPOp(ptr.type, ptr, [woff], [-(2**31)], T.i8, None).result
                llvm.InlineAsmOp(None, [p, as_ir_value(off), as_ir_value(rsrc)],
                                 f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen" + (" nt" if aux & 2 else "") + " lds",
                                 "s,v,s", has_side_effects=True)

            def dstream(rsrc, n, kc):
                base = expert * kc
                for it, st in range(0, n, 1, init=[fx.Int32(0)]):
                    for d in range_constexpr(D):
                        local = q * n * D + fx.Int32(it) * D + d
                        ok = std_arith.CmpIOp(std_arith.CmpIPredicate.slt, as_ir_value(fx.Int32(local)),
                                              as_ir_value(kc)).result
                        off = sel(ok, (base + local) * CHUNK + lane_off, OOB)
                        dma(rsrc, d, off,
                            f"s_waitcnt vmcnt({D})\n\t" if d == 0 else "")
                    res = yield [st[0]]

            for j in range_constexpr(4):
                if const_expr(segs[j]):
                    dstream(rs[j], Ns[j], Ks[j])
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)

    @flyc.jit
    def launch(X0: fx.Tensor, X1: fx.Tensor, X2: fx.Tensor, X3: fx.Tensor, IDS: fx.Tensor, C: fx.Tensor,
               NIDS: fx.Int32, NI: fx.Int32, S: fx.Int32,
               N0: fx.Int32, N1: fx.Int32, N2: fx.Int32, N3: fx.Int32,
               K0: fx.Int32, K1: fx.Int32, K2: fx.Int32, K3: fx.Int32, G: fx.Int32, stream: fx.Stream):
        probe(X0, X1, X2, X3, IDS, C, NIDS, NI, S, N0, N1, N2, N3, K0, K1, K2, K3).launch(
            grid=(G, 1, 1), block=(THREADS, 1, 1), stream=stream)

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


def _bytes(t):
    return t.view(torch.uint8).reshape(-1) if t.element_size() == 1 else t.reshape(-1).view(torch.uint8)


def runner(mode, S=4, W=4, D=4, split=False, kernels=1, G=None, route=True, aux=0):
    """A ``run`` with the op's call. read/dma/readmfma/compute: 513*S workgroups of W waves, in one launch, or in
    two (split=True: w1 and its scales, then w2 and its scales, as the two GEMM stages read them). launch: G
    workgroups, ``kernels`` launches. write: G workgroups store ``out``."""
    def run(*, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, out, **_):
        E = w1.shape[0]
        xs = [_bytes(w1), _bytes(w1_scale), _bytes(w2), _bytes(w2_scale)]
        kc = [x.numel() // E // CHUNK for x in xs]  # 1 KB chunks per expert of each tensor
        ids = topk_ids.reshape(-1)
        nids = ids.numel()
        ni = _ceil(nids, WARP)
        stream = fx.Stream(torch.cuda.current_stream(w1.device))
        if mode == "launch":
            c = _scratch(w1.device, 4 * (G or 1) + 64)
            fn = build(mode, W, 1, (False,) * 4)
            for _ in range(kernels):
                fn(xs[0], xs[1], xs[2], xs[3], ids, c, nids, ni, 1, 0, 0, 0, 0, 1, 1, 1, 1, G or 1, stream)
            return
        if mode == "write":
            g = G or 256
            nchunks = _ceil(out.numel() * out.element_size(), CHUNK)
            n0 = _ceil(nchunks, g * W * D)
            fn = build(mode, W, D, (False,) * 4)
            ob = out.view(torch.int32)
            fn(xs[0], xs[1], xs[2], xs[3], ids, ob, nids, ni, 1, n0, 0, 0, 0, 1, 1, 1, 1, g, stream)
            return
        c = _scratch(w1.device, 4096)
        waves = S * W
        ns = [_ceil(_ceil(k, waves), D) for k in kc]
        if mode == "compute":
            ns = [_ceil(_ceil(MFMA_PER_EXPERT, waves), D), 0, 0, 0]
        groups = [(True, True, False, False), (False, False, True, True)] if split else [(True,) * 4]
        for segs in groups:
            fn = build(mode, W, D, segs, _ceil(nids, 4 * WARP), route, aux)
            for _ in range(kernels):
                fn(xs[0], xs[1], xs[2], xs[3], ids, c, nids, ni, S, *ns, *kc, E * S, stream)
    return run
