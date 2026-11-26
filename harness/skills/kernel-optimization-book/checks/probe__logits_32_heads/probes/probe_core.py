"""Probe kernels for fp8 paged MQA logits (32 heads, 64-token preshuffled pages): each does one part of a call's
work and nothing else. One builder, a compile-time mode; the load, MFMA and store forms are those of the A/B kernel
/shared/ab_kernels/p2B (request-major body): a page is 8 buffer_load_dwordx4 + 1 buffer_load_dword per lane of one
wave (8448 B), a (request, page) is 8 v_mfma_scale_f32_16x16x128_f8f6f4 (2 head tiles x 4 token tiles), a logit
is one buffer_store_dword per lane.

  launch    every workgroup's lane 0 stores one dword, nothing else
  read      a list of page ids (the block table: every reference, once per request; or the distinct pages of the
            call, once each) walked by G workgroups x W waves, each wave a contiguous run of the list, D pages in
            flight per wave (a loop-carried prefetch of the next D pages); the words are XORed and stored only if
            the XOR equals a magic value (never in practice; the compiler cannot know)
  mfma      the call's MFMAs (8 per reference) on register operands, the B operand XORed with the loop counter so
            nothing is loop-invariant; no loads but the query
  compute   mfma + the logit epilogue (relu, per-head weight, head reduction by permlane swaps, token scale)
  readcomp  read + compute in one loop: each loaded page is the B operand of R references' MFMAs and epilogues
            (R = 0: a runtime loop giving each page of the list its exact share of the block table's references)
            while the next D pages are in flight (p2B's request-major body with the logit store cut out)
  full      readcomp with R = 0 and every reference's 64 logits stored (256 B a reference, one dword a lane):
            read + compute + write in one loop
  write     the logits' batch x max_seq_len x 4 bytes stored, one dword per lane, 256 B per wave-store

Grid, run lengths and list lengths are runtime arguments, so one compile serves every shape."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import fly, llvm, vector
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

Vec = fx.Vector
N_HEADS, HEAD_DIM, PAGE = 32, 128, 64
PAGE_BYTES = PAGE * (HEAD_DIM + 4)  # 8448
KEY_BYTES = PAGE * HEAD_DIM
TILE_BYTES = 16 * HEAD_DIM
N_TILES = PAGE // 16
_NEUTRAL_E8M0 = 0x7F7F7F7F
_BUFFER_FLAGS = (7 << 12) | (4 << 15)
MAGIC = 0x1234567
BIG = 0x7FFFFFF0


def _unwrap(v):
    if hasattr(v, "ir_value") and not isinstance(v, ir.Value):
        return v.ir_value()
    return v


def _rsrc(t, nbytes):
    raw = extract_to_ir_values(t)[0]
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    base = fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)
    ptr_type = fx.PointerType.get(T.i8, fx.AddressSpace.Generic, 1)
    base_ptr = fx.to_llvm_ptr(fx.inttoptr(ptr_type, _unwrap(base)))
    return fx.rocdl.make_buffer_rsrc(ir.Type.parse("!llvm.ptr<8>"), base_ptr, fx.Int16(0).ir_value(),
                                     llvm.zext(T.i64, _unwrap(fx.Int32(nbytes))), fx.Int32(_BUFFER_FLAGS).ir_value())


def _aux(v=0):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), v)


def _load(rsrc, off, n, dtype=None, cpol=0):
    elem = T.i32 if dtype is None else dtype
    ty = elem if n == 1 else ir.VectorType.get([n], elem)
    return fx.rocdl.raw_ptr_buffer_load(ty, rsrc, fx.Int32(off).ir_value(), fx.Int32(0).ir_value(), aux=_aux(cpol))


def _sload(rsrc, off):
    i128 = ir.IntegerType.get_signless(128)
    v4 = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    r4 = llvm.bitcast(v4, llvm.ptrtoint(i128, _unwrap(rsrc)))
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.s.buffer.load.i32",
                                        [r4, fx.Int32(off).ir_value(), fx.Int32(0).ir_value()], [], []))


def _store(rsrc, off, value):
    fx.rocdl.raw_ptr_buffer_store(_unwrap(value), rsrc, fx.Int32(off).ir_value(), fx.Int32(0).ir_value(),
                                  aux=_aux(0))


def _cat(lo, hi):
    return Vec(lo).shuffle(Vec(hi), list(range(8)))


def _swap(width, a, b):
    i1 = ir.IntegerType.get_signless(1)
    no = llvm.mlir_constant(ir.IntegerAttr.get(i1, 0))
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    ai = llvm.bitcast(T.i32, _unwrap(fx.Float32(a)))
    bi = llvm.bitcast(T.i32, _unwrap(fx.Float32(b)))
    st = llvm.call_intrinsic(pair, f"llvm.amdgcn.permlane{width}.swap", [ai, bi, no, no], [], [])
    x = fx.Float32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, st, [0])))
    y = fx.Float32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, st, [1])))
    return x, y


def _reduce_tiles(sums):
    x0, y0 = _swap(32, sums[0], sums[2])
    x1, y1 = _swap(32, sums[1], sums[3])
    p, q = _swap(16, x0 + y0, x1 + y1)
    return p + q


def _mfma(a_pack, b_pack):
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
    a = fx.make_rmem_tensor(8, fx.Int32)
    a.store(Vec(a_pack))
    b = fx.make_rmem_tensor(8, fx.Int32)
    b.store(Vec(b_pack))
    c = fx.make_rmem_tensor(4, fx.Float32)
    c.store(Vec.filled(4, 0.0, fx.Float32))
    ident = fx.Int32(_NEUTRAL_E8M0)
    fx.gemm(atom, c, a, b, c, scale_a=ident, scale_b=ident)
    return Vec(c.load())


def _bcast(n, x):
    return vector.broadcast(ir.VectorType.get([n], T.i32), _unwrap(fx.Int32(x)))


def _bxor(v, s):
    return std_arith.XOrIOp(_unwrap(Vec(v)), _bcast(4, s)).result


def _fence(v):
    """p2B's re-definition through an empty inline asm: the load is waited on here, not drained earlier."""
    raw = _unwrap(v)
    return llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=False)


def _xor(x, v, n):
    for q in range_constexpr(n):
        w = Vec(v)[q] if n > 1 else v
        w = llvm.bitcast(T.i32, _unwrap(w)) if n == 1 else _unwrap(fx.Int32(w))
        x = fx.Int32(std_arith.XOrIOp(_unwrap(x), w).result)
    return x


@functools.lru_cache(maxsize=None)
def build(mode, W, D, R, NT=0):
    THREADS = W * 64

    @flyc.kernel(name=f"logits_probe_{mode}_W{W}_D{D}_R{R}_nt{NT}", known_block_size=[THREADS, 1, 1])
    def probe(Q: fx.Tensor, KV: fx.Tensor, WT: fx.Tensor, IDX: fx.Tensor, OUT: fx.Tensor,
              KVB: fx.Int32, NREF: fx.Int32, PER: fx.Int32, NOUT: fx.Int32, RTOT: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        l16 = lane % 16
        g = lane // 16
        wid = tid // 64
        blk = fx.Int32(fx.block_idx.x)
        gw = blk * W + wid
        kv_rs = _rsrc(KV, KVB)
        idx_rs = _rsrc(IDX, NREF * 4)
        out_rs = _rsrc(OUT, NOUT * 4)
        q_rs = _rsrc(Q, fx.Int32(N_HEADS * HEAD_DIM))
        w_rs = _rsrc(WT, fx.Int32(N_HEADS * 4))
        start = gw * PER
        n_it = (PER + (D - 1)) // D

        def magic_store(word):
            if word == fx.Int32(MAGIC):
                _store(out_rs, lane * 4, word)

        if const_expr(mode == "launch"):
            if tid == 0:
                _store(out_rs, blk * 4, gw)

        if const_expr(mode == "write"):
            # PER output pages (64 logits, 256 B) per wave, D stores per iteration
            val = fx.Float32(gw)
            for it, st in range(fx.Int32(0), n_it, fx.Int32(1), init=[fx.Int32(0)]):
                for d in range_constexpr(D):
                    j = fx.Int32(it) * D + d
                    pg = start + j
                    off = ((j < PER) & (pg < NREF)).select(pg * 256 + lane * 4, fx.Int32(BIG))
                    _store(out_rs, off, val)
                yield [st[0]]

        if const_expr(mode in ("read", "readcomp", "full", "mfma", "compute")):
            a_packs, w_frags = [], []
            for mi in range_constexpr(2):
                qb = l16 * HEAD_DIM + g * 32 + mi * 16 * HEAD_DIM
                a_packs.append(_cat(_load(q_rs, qb, 4), _load(q_rs, qb + 16, 4)))
                w_frags.append(Vec(_load(w_rs, (mi * 16 + g * 4) * 4, 4, T.f32)))
            zero = fx.Float32(0.0)

            def logit(page, salt):
                # page: 8 dwordx4 + scale dword; returns this lane's logit of the page for one request
                sums = []
                for t in range_constexpr(N_TILES):
                    b_pack = _cat(page[2 * t], page[2 * t + 1])
                    if const_expr(salt is not None):
                        b_pack = _cat(_bxor(page[2 * t], salt), page[2 * t + 1])
                    total = zero
                    for mi in range_constexpr(2):
                        sc = _mfma(a_packs[mi], b_pack)
                        if const_expr(mode == "mfma"):
                            total = total + fx.Float32(sc[0]) + fx.Float32(sc[1]) + fx.Float32(sc[2]) + fx.Float32(sc[3])
                        else:
                            for ii in range_constexpr(4):
                                total = total + fx.Float32(sc[ii]).maximumf(zero) * fx.Float32(w_frags[mi][ii])
                    sums.append(total)
                if const_expr(mode == "mfma"):
                    return sums[0] + sums[1] + sums[2] + sums[3]
                return _reduce_tiles(sums) * fx.Float32(page[2 * N_TILES])

        if const_expr(mode in ("mfma", "compute")):
            # PER references per wave, 8 MFMAs each, B from registers made distinct per reference
            page = [_bcast(4, lane * 977 + t) for t in range_constexpr(2 * N_TILES)] + [fx.Float32(1.0)]
            for it, st in range(fx.Int32(0), PER, fx.Int32(1), init=[zero]):
                acc = fx.Float32(st[0]) + logit(page, fx.Int32(it) + gw)
                res = yield [acc]
            magic_store(fx.Int32(llvm.bitcast(T.i32, _unwrap(fx.Float32(res[0] if isinstance(res, (list, tuple)) else res)))))

        if const_expr(mode in ("read", "readcomp", "full")):
            def pid_at(j):
                ref = start + j
                ok = (j < PER) & (ref < NREF)
                pid = _sload(idx_rs, ok.select(ref, fx.Int32(0)) * 4)
                return ok.select(pid * PAGE_BYTES, KVB)  # past num_records: no traffic, zeros

            def load_page(pb):
                base = pb + g * 512 + l16 * 16
                vs = []
                for t in range_constexpr(N_TILES):
                    vs.append(_load(kv_rs, base + t * TILE_BYTES, 4, cpol=NT))
                    vs.append(_load(kv_rs, base + t * TILE_BYTES + 256, 4, cpol=NT))
                vs.append(_load(kv_rs, pb + KEY_BYTES + lane * 4, 1, T.f32, cpol=NT))
                return vs

            # each iteration issues D pages' loads (9 D loads a lane), then consumes them: D pages in flight a
            # wave, the wait covered by the other waves of the SIMD; the next D page ids are loaded a step ahead
            NP = 2 * N_TILES + 1
            n_it = (PER + (D - 1)) // D

            def set_pids(j0):
                return [pid_at(j0 + d) for d in range_constexpr(D)]

            init = [fx.Int32(gw), zero] + set_pids(fx.Int32(0))
            for it, st in range(fx.Int32(0), n_it, fx.Int32(1), init=init):
                x, acc = fx.Int32(st[0]), fx.Float32(st[1])
                pages = []
                for d in range_constexpr(D):
                    pages.append(load_page(fx.Int32(st[2 + d])))
                nxt = set_pids((fx.Int32(it) + 1) * D)
                for d in range_constexpr(D):
                    page = pages[d]
                    if const_expr(mode == "read"):
                        for t in range_constexpr(2 * N_TILES):
                            x = _xor(x, page[t], 4)
                        x = _xor(x, page[2 * N_TILES], 1)
                    elif const_expr(R > 0):
                        for r in range_constexpr(R):
                            acc = acc + logit(page, None if R == 1 else fx.Int32(r))
                    else:
                        # R == 0: page j of the list computes its exact share of the RTOT references,
                        # RTOT // NREF plus one for the first RTOT % NREF pages (a runtime loop, as a page-major
                        # kernel loops over a page's references)
                        j = start + fx.Int32(it) * D + d
                        n_r = (RTOT // NREF) + (j < RTOT % NREF).select(fx.Int32(1), fx.Int32(0))
                        n_r = ((fx.Int32(it) * D + d < PER) & (j < NREF)).select(n_r, fx.Int32(0))
                        ref0 = j * (RTOT // NREF) + (j < RTOT % NREF).select(j, RTOT % NREF)
                        for r, rs in range(fx.Int32(0), n_r, fx.Int32(1), init=[acc]):
                            racc = fx.Float32(rs if not isinstance(rs, (list, tuple)) else rs[0])
                            val = logit(page, fx.Int32(r))
                            if const_expr(mode == "full"):
                                # the reference's 64 logits, 256 B, in reference order (a real kernel scatters
                                # them over the requests' rows in 256 B pieces)
                                _store(out_rs, (ref0 + fx.Int32(r)) * 256 + lane * 4, val)
                            racc = racc + val
                            rres = yield [racc]
                        acc = fx.Float32(rres if not isinstance(rres, (list, tuple)) else rres[0])
                res = yield [x, acc] + nxt
            if const_expr(mode == "read"):
                magic_store(fx.Int32(res[0]))
            else:
                magic_store(fx.Int32(llvm.bitcast(T.i32, _unwrap(fx.Float32(res[1])))))

    @flyc.jit
    def launch(Q: fx.Tensor, KV: fx.Tensor, WT: fx.Tensor, IDX: fx.Tensor, OUT: fx.Tensor, KVB: fx.Int32,
               NREF: fx.Int32, PER: fx.Int32, NOUT: fx.Int32, RTOT: fx.Int32, G: fx.Int32, stream: fx.Stream):
        probe(Q, KV, WT, IDX, OUT, KVB, NREF, PER, NOUT, RTOT).launch(grid=(G, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 2, "fast_fp_math": True}
    return launch


_UNIQUE = {}


def distinct_pages(block_tables):
    """The distinct page ids of the block table, int32, cached per tensor (computed on the first, untimed call:
    a graph replay reuses the cached list, so the reading has no unique() in it)."""
    key = (block_tables.data_ptr(), tuple(block_tables.shape))
    if key not in _UNIQUE:
        _UNIQUE[key] = torch.unique(block_tables.reshape(-1)).to(torch.int32).contiguous()
    return _UNIQUE[key]


def runner(mode, G, W=4, D=2, kernels=1, source="refs", R=1, nt=0):
    """A ``run`` with the op's call: G workgroups of W waves, D pages in flight a wave; ``source`` 'refs' walks
    every block-table entry, 'distinct' every distinct page once; readcomp computes R references a page; nt=2 loads the keys non-temporally (p2B's cache policy at batch <= 2)."""
    def run(*, q, kv_cache, weights, context_lens, block_tables, logits, page_size=64, preshuffled=True):
        batch, max_blocks = block_tables.shape
        idx = distinct_pages(block_tables) if source == "distinct" else block_tables.reshape(-1)
        nref = idx.numel()
        if mode == "write":
            nref = logits.numel() // 64
        if mode in ("mfma", "compute"):
            nref = batch * max_blocks  # references to compute
        waves = G * W
        per = -(-nref // waves)
        fn = build(mode, W, D, R, nt)
        stream = fx.Stream(torch.cuda.current_stream(q.device))
        args = (q.view(torch.uint8).reshape(-1), kv_cache.reshape(-1), weights.reshape(-1), idx, logits.reshape(-1),
                kv_cache.numel(), nref, per, logits.numel(), block_tables.numel(), G, stream)
        for _ in range(kernels):
            fn(*args)
    return run
