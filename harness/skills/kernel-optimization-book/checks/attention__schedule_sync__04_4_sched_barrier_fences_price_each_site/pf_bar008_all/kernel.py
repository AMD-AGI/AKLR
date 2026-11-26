"""Fp8 MLA prefill with lse for Kimi-K3 in FlyDSL on gfx950, one sequence: a cast launch (q prescaled for the folded
bit-pattern softmax exp2), then the dual-wave fp8 attention of ``fa_fp8.py``; a non-causal shape split over the keys
runs persistent from a per-shape segment table, other non-causal shapes past one round of CUs over row chunks."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import T

from .fa_fp8 import (
    _FP8_AUTOSPLIT_FIXED_TILES,
    _FP8_BLOCK_N,
    _fp8_auto_kv_splits,
    _num_cu,
    flydsl_flash_attn_fp8_func,
    flydsl_flash_attn_fp8_persist,
)
from .fmha_pipeline import DUALWAVE_SWP_BLOCK_M, FOLD_LOGIT_LOG2
from .kernels_common import LOG2E

N_HEADS = 12
Q_PRESCALE = LOG2E * 2.0**-FOLD_LOGIT_LOG2  # q is rounded at sm_scale * this
ATTN_SCALE = 1.0 / Q_PRESCALE  # the softmax scale on the prescaled q: the fold's log2-domain logit factor
QK_DIM = 192
V_DIM = 128

# --- FlyDSL cast: block b owns unroll x 256 consecutive 8-element rows of one tensor (the blocks of q come first, then
# k, then v), each lane one 16-byte nontemporal bf16 load and one 8-byte fp8 store per step. The buffers' sizes bound
# the tails. Block 0's first two lanes also write the four fp32 descales (1.0) the attention reads.
CAST_THREADS = 256
CAST_VEC = 8
CAST_UNROLL = 2
CAST_LOAD_POLICY = 2  # slc: nontemporal, the bf16 inputs are read once
CAST_STORE_POLICY = 16  # sc1: device scope, so the attention on every XCD finds the fp8 outputs
_ONE_F32_BITS = 0x3F800000


def _flat_view(ptr, dtype, n_rows, width):
    t = fx.make_view(fx.recast_iter(dtype, ptr), fx.make_layout((n_rows, width), (width, 1)))
    return fx.rocdl.make_buffer_tensor(t, max_size=False)


@functools.cache
def compile_cast(unroll: int):
    rows_per_block = CAST_THREADS * unroll

    @flyc.kernel(known_block_size=[CAST_THREADS, 1, 1])
    def cast_kernel(
        q: fx.Pointer, k: fx.Pointer, v: fx.Pointer,  # bf16
        qo: fx.Pointer, ko: fx.Pointer, vo: fx.Pointer,  # fp8 bytes, as i32 pairs
        desc: fx.Pointer,  # four fp32 descales, as two i32 pairs
        nq: fx.Int32, nk: fx.Int32, nv: fx.Int32,  # 8-element rows
        bq: fx.Int32, bk: fx.Int32,  # blocks of q, of q and k
        qs: fx.Float32,  # q's scale before its rounding (k and v keep scale 1)
    ):  # fmt: skip
        tid = fx.thread_idx.x
        bx = fx.block_idx.x
        reg_in = fx.make_layout(CAST_VEC, 1)
        reg_out = fx.make_layout(2, 1)
        atom_in = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CAST_LOAD_POLICY), fx.BFloat16)
        atom_out = fx.make_copy_atom(fx.rocdl.BufferCopy64b(CAST_STORE_POLICY), fx.Int32)

        if bx == fx.Int32(0):
            if tid < fx.Int32(2):
                g_desc = _flat_view(desc, fx.Int32, 2, 2)
                one = fx.Int32(_ONE_F32_BITS)
                res = fx.make_rmem_tensor(reg_out, fx.Int32)
                res.store(fx.Vector.from_elements([one, one], dtype=fx.Int32))
                fx.copy_atom_call(atom_out, res, fx.slice(g_desc, (tid, None)))

        def body(src, dst, n, b, scale=None):
            g_in = _flat_view(src, fx.BFloat16, n, CAST_VEC)
            g_out = _flat_view(dst, fx.Int32, n, 2)
            row0 = b * fx.Int32(rows_per_block) + tid
            vals = []
            for u in fx.range_constexpr(unroll):
                row = row0 + fx.Int32(u * CAST_THREADS)
                frag = fx.make_rmem_tensor(reg_in, fx.BFloat16)
                fx.copy_atom_call(atom_in, fx.slice(g_in, (row, None)), frag)
                vals.append(frag.load())
            for u in fx.range_constexpr(unroll):
                row = row0 + fx.Int32(u * CAST_THREADS)
                x = vals[u]
                f = [x[i].to(fx.Float32) for i in fx.range_constexpr(CAST_VEC)]
                if scale is not None:
                    f = [fi * scale for fi in f]
                words = []
                for w in fx.range_constexpr(2):
                    lo = fx.rocdl.cvt_pk_fp8_f32(
                        T.i32, f[4 * w].ir_value(), f[4 * w + 1].ir_value(), fx.Int32(0).ir_value(), False
                    )
                    hi = fx.rocdl.cvt_pk_fp8_f32(
                        T.i32, f[4 * w + 2].ir_value(), f[4 * w + 3].ir_value(), lo, True
                    )
                    words.append(fx.Int32(hi))
                res = fx.make_rmem_tensor(reg_out, fx.Int32)
                res.store(fx.Vector.from_elements(words, dtype=fx.Int32))
                fx.copy_atom_call(atom_out, res, fx.slice(g_out, (row, None)))

        if bx < bq:
            body(q, qo, nq, bx, qs)
        elif bx < bk:
            body(k, ko, nk, bx - bq)
        else:
            body(v, vo, nv, bx - bk)

    @flyc.jit
    def launch(
        q: fx.Pointer, k: fx.Pointer, v: fx.Pointer,
        qo: fx.Pointer, ko: fx.Pointer, vo: fx.Pointer, desc: fx.Pointer,
        nq: fx.Int32, nk: fx.Int32, nv: fx.Int32,
        bq: fx.Int32, bk: fx.Int32, n_blocks: fx.Int32, qs: fx.Float32,
        stream: fx.Stream,
    ):  # fmt: skip
        assert unroll >= 1  # the unroll is a closure int the launcher reads, so it is part of the cache key
        cast_kernel(q, k, v, qo, ko, vo, desc, nq, nk, nv, bq, bk, qs).launch(
            grid=(n_blocks, 1, 1), block=(CAST_THREADS, 1, 1), stream=stream
        )

    return launch


# CAST_VEC-wide rows one launch converts of each tensor: their byte offsets stay within int32 (2**26 rows are 1 GiB
# of bf16)
CAST_MAX_ROWS = 1 << 26


def cast_fp8(q, k, v, qf, kf, vf, desc, unroll: int, q_scale: float = 1.0):
    """q * q_scale, k, v (contiguous bf16) -> qf, kf, vf (contiguous fp8 e4m3fn) in one launch, one per CAST_MAX_ROWS
    rows of the largest past that; the first launch also sets desc to four unit fp32 descales."""
    counts = [x.numel() // CAST_VEC for x in (q, k, v)]
    rows = CAST_THREADS * unroll
    cb = lambda n: (n + rows - 1) // rows  # noqa: E731
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    for r0 in range(0, max(counts), CAST_MAX_ROWS):
        nq, nk, nv = (min(max(n - r0, 0), CAST_MAX_ROWS) for n in counts)
        bq, bk, bv = cb(nq), cb(nk), cb(nv)
        src = [x.data_ptr() + r0 * CAST_VEC * 2 for x in (q, k, v)]
        dst = [x.data_ptr() + r0 * CAST_VEC for x in (qf, kf, vf)]
        compile_cast(unroll)(
            *(flyc.from_c_void_p(fx.BFloat16, p) for p in src), *(flyc.from_c_void_p(fx.Int32, p) for p in dst),
            flyc.from_c_void_p(fx.Int32, desc.data_ptr()),
            nq, nk, nv, bq, bq + bk, max(bq + bk + bv, 1), float(q_scale), stream,
        )  # fmt: skip


# --- Row chunks: a non-causal shape with more (q-block, head) workgroups than CUs leaves its last round partly idle
# under any one split count, so whole rounds of q-blocks run unsplit, then the remaining rows with the split count
# fa_fp8's makespan model picks for them alone, each chunk its own launch.
ROW_BLOCK = DUALWAVE_SWP_BLOCK_M
MIN_SPLIT_KV = 2048  # shorter KV gains nothing from splitting, so it keeps the single launch


@functools.cache
def _row_chunks(n_q: int, n_kv: int, causal: bool, num_cu: int):
    """[(row0, row1, num_kv_splits or None for auto)] for one sequence, or None for the single auto launch."""
    blocks = -(-n_q // ROW_BLOCK)
    full = num_cu // N_HEADS  # q-blocks one unsplit round holds
    if causal or n_kv < MIN_SPLIT_KV or full < 1 or blocks * N_HEADS <= num_cu:
        return None
    chunks, r0 = [], 0
    while n_q - r0 > full * ROW_BLOCK:
        chunks.append((r0, r0 + full * ROW_BLOCK, 1))
        r0 += full * ROW_BLOCK
    chunks.append((r0, n_q, None))
    return tuple(chunks)


SEG_COST = 5  # fixed cost of one persistent segment (prologue, pipeline fill, epilogue), in key-tile steps
SNAP_CHOICES = (0, 4, 8, 16, 24)  # a cut this close to a pair's edge moves onto it
MIN_SEG_TILES = 16  # the split work must give each workgroup at least this many tiles
THREE_SEG_MIN_TILES = 256  # a third segment pays only over this many key tiles per pair...
THREE_SEG_MAX_KV = 160 << 20  # ...and while the fp8 keys and values stay this small (cache-resident)
NUM_XCD = 8  # workgroup ids equal mod this run on one XCD and share its L2
GANGS = (8, 4)  # workgroups that run the same key tiles of a gang's pairs side by side on one XCD, largest first
PERSIST_MARGIN = 0.93  # an unsplit single round switches to persistent only below this fraction of its tile span


def _even_cuts(total: int, n: int, tiles: int, snap: int):
    """n runs [a, b) of near-equal, even length over total tiles; a cut within snap tiles of a pair's edge moves
    onto it."""
    cuts = [0]
    for i in range(1, n):
        c = 2 * round(i * total / (2 * n))
        r = c % tiles
        if 0 < r < snap:
            c -= r
        elif 0 < tiles - r < snap:
            c += tiles - r
        cuts.append(min(max(c, cuts[-1]), total))
    cuts.append(total)
    return zip(cuts, cuts[1:])


def _persist_schedule(pairs: int, tiles: int, wgs: int, snap: int):
    """Each workgroup's [(pair, t0, t1)]: past wgs pairs, workgroup i first runs pair i whole (in lockstep, sharing
    L2), then the q-block-major (pair, tile) sequence of the rest is cut into wgs runs (head-major ran slower)."""
    first = wgs if pairs > wgs else 0
    sched = []
    for i, (a, b) in enumerate(_even_cuts((pairs - first) * tiles, wgs, tiles, snap)):
        segs = [(i, 0, tiles)] if i < first else []
        while a < b:
            k, t0 = divmod(a, tiles)
            t1 = min(tiles, t0 + b - a)
            segs.append((first + k, t0, t1))
            a += t1 - t0
        sched.append(segs)
    return sched


def _persist_schedule_gang(pairs: int, tiles: int, wgs: int, snap: int):
    """_persist_schedule with the rest taken head-major in rows of GANG pairs cut into wgs // GANG runs, a gang's
    members running the same key tiles of their row on workgroups equal mod NUM_XCD; GANG is the largest of GANGS
    that divides both. None when none does, or the plain cut already keeps a head's pairs on one XCD at equal
    tiles."""
    first = wgs if pairs > wgs else 0
    rest = sorted(range(first, pairs), key=lambda p: (p % N_HEADS, p // N_HEADS))
    if not rest:
        return None
    if N_HEADS * wgs % len(rest) == 0 and N_HEADS * wgs // len(rest) % NUM_XCD == 0:
        return None
    for GANG in GANGS:
        if len(rest) % GANG == 0 and wgs % (NUM_XCD * GANG) == 0:
            break
    else:
        return None
    sched = [[(i, 0, tiles)] if i < first else [] for i in range(wgs)]
    for g, (a, b) in enumerate(_even_cuts(len(rest) // GANG * tiles, wgs // GANG, tiles, snap)):
        wg0 = g % NUM_XCD + NUM_XCD * GANG * (g // NUM_XCD)
        while a < b:
            r, t0 = divmod(a, tiles)
            t1 = min(tiles, t0 + b - a)
            for m in range(GANG):
                sched[wg0 + NUM_XCD * m].append((rest[GANG * r + m], t0, t1))
            a += t1 - t0
    return sched


@functools.cache
def _persist_plan(n_q: int, n_kv: int, causal: bool, num_cu: int, device: int):
    """The persistent launch's tables for one sequence, or None: (segment table, pieces per pair, workgroups, words
    per workgroup, most pieces of a pair). The snap distance minimises the busiest workgroup's tiles plus segment
    costs."""
    blocks = -(-n_q // ROW_BLOCK)
    pairs = blocks * N_HEADS
    if causal or n_kv < MIN_SPLIT_KV:
        return None
    tiles = max((-(-n_kv // _FP8_BLOCK_N) + 1) // 2 * 2, 4)
    gate = None
    if pairs <= num_cu and _fp8_auto_kv_splits(1, N_HEADS, n_q, n_kv, False, num_cu, ROW_BLOCK) < 2:
        if tiles < THREE_SEG_MIN_TILES:
            return None  # a short shape the split-K launch would not split keeps its single unsplit round
        # a long one runs persistent only if its busiest workgroup beats the unsplit round by the margin
        gate = PERSIST_MARGIN * (-(-n_kv // _FP8_BLOCK_N) + _FP8_AUTOSPLIT_FIXED_TILES)
    if (pairs - (num_cu if pairs > num_cu else 0)) * tiles < num_cu * MIN_SEG_TILES:
        return None  # too little split work per workgroup to pay for a segment
    best = None
    gang = False
    for maker in (_persist_schedule_gang, _persist_schedule):
        for snap in SNAP_CHOICES:
            sched = maker(pairs, tiles, num_cu, snap)
            if sched is None:
                break
            span = max(sum(t1 - t0 + SEG_COST for _, t0, t1 in segs) for segs in sched)
            if best is None or span < best[0]:
                best = (span, sched)
        if best is not None:
            gang = maker is _persist_schedule_gang
            break
    if gate is not None and best[0] > gate:
        return None
    sched = best[1]
    pieces = [0] * pairs
    for segs in sched:
        for p, _, _ in segs:
            pieces[p] += 1
    max_segs = max(len(segs) for segs in sched)
    kv_bytes = n_kv * N_HEADS * (QK_DIM + V_DIM)
    three_ok = tiles >= THREE_SEG_MIN_TILES and (kv_bytes <= THREE_SEG_MAX_KV or gang)
    if pairs > num_cu and (max_segs > 3 or (max_segs == 3 and not three_ok)):
        # the row chunks run these: a third segment's fixed cost outweighs the balance over few keys, and over many
        # the scattered key reads fall out of cache (a gang shares its reads)
        return None
    row = 1 + 4 * max_segs
    seen = [0] * pairs
    table = []
    for segs in sched:
        words = [len(segs)]
        for p, t0, t1 in segs:
            words += [p, t0, t1, seen[p] if pieces[p] > 1 else -1]
            seen[p] += 1
        table += words + [0] * (row - len(words))
    dev = torch.device("cuda", device)
    return (
        torch.tensor(table, dtype=torch.int32, device=dev),
        torch.tensor(pieces, dtype=torch.int32, device=dev),
        num_cu,
        row,
        (num_cu if pairs > num_cu else 0) // N_HEADS * ROW_BLOCK,
        max(max(pieces), 2),
    )


def run(*, q, k, v, cu_seqlens_q, qkv_fp8, causal, cu_seqlens_k, sm_scale, output, lse):
    """Write one sequence's fp8 MLA prefill into output and its lse."""
    # one sequence, whose offsets the row counts fix (the sequence count this kernel's workloads measure)
    assert cu_seqlens_q.shape[0] == 2
    n_q, n_kv = q.shape[0], k.shape[0]
    fp8 = torch.float8_e4m3fn
    nq_el, nk_el, nv_el = q.numel(), k.numel(), v.numel()
    d0 = (nq_el + nk_el + nv_el + 15) // 16 * 16  # the descales after the fp8 rows, 16-byte aligned
    buf = torch.empty(d0 + 16, dtype=fp8, device=q.device)
    qf = buf[:nq_el].view(q.shape)
    kf = buf[nq_el : nq_el + nk_el].view(k.shape)
    vf = buf[nq_el + nk_el : nq_el + nk_el + nv_el].view(v.shape)
    desc = buf[d0 : d0 + 16].view(torch.float32)
    cast_fp8(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        qf,
        kf,
        vf,
        desc,
        CAST_UNROLL,
        float(sm_scale) * Q_PRESCALE,
    )
    kf4 = kf.view(1, n_kv, N_HEADS, QK_DIM)
    vf4 = vf.view(1, n_kv, N_HEADS, V_DIM)
    q_flat, o_flat, l_flat = qf.view(-1), output.view(-1), lse.view(-1)
    plan = _persist_plan(n_q, n_kv, bool(causal), _num_cu(q.device), q.device.index or 0)
    if plan is not None:
        table, pieces, wgs, row, row0, max_splits = plan
        flydsl_flash_attn_fp8_persist(
            qf.view(1, n_q, N_HEADS, QK_DIM), kf4, vf4, output.view(1, n_q, N_HEADS, V_DIM), l_flat, table, pieces,
            wgs=wgs, row=row, row0=row0, max_splits=max_splits, softmax_scale=ATTN_SCALE,
            q_descale=desc[0:1], k_descale=desc[1:2], v_descale=desc[2:3],
        )  # fmt: skip
        return
    chunks = _row_chunks(n_q, n_kv, bool(causal), _num_cu(q.device))
    if chunks is None:
        chunks = ((0, n_q, None),)
        block_m = None
    else:
        block_m = ROW_BLOCK
    for r0, r1, splits in chunks:
        n = r1 - r0
        flydsl_flash_attn_fp8_func(
            q_flat[r0 * N_HEADS * QK_DIM : r1 * N_HEADS * QK_DIM].view(1, n, N_HEADS, QK_DIM), kf4, vf4,
            softmax_scale=ATTN_SCALE, causal=bool(causal), num_kv_splits=splits,
            fp8_block_m=block_m if splits == 1 else None,
            q_descale=desc[0:1], k_descale=desc[1:2], v_descale=desc[2:3],
            out=o_flat[r0 * N_HEADS * V_DIM : r1 * N_HEADS * V_DIM].view(1, n, N_HEADS, V_DIM), return_lse=True,
            lse=l_flat[r0 * N_HEADS : r1 * N_HEADS].view(1, N_HEADS, n),
        )  # fmt: skip


# Every build is keyed by a bounded menu, none by the exact token counts: the rescale threshold (4 or 6), block_m
# (128 or 256), the split count (fa_fp8's candidates, or a persistent plan's pieces), the persistent table's row width
# (5, 9 or 13 words) and unsplit row count, and the workgroup count (the device's CUs). The plans that choose among
# them are host functions of the shape, memoised; any token count of a range costs what the measured ones do.
RANGE_SAFE = True

# vLLM's prefill shapes: new tokens over the cached prefix (AgentX rounds of about 4.6k over about 63k; 7680-token
# chunks), bounded so warm_up fits a rank's few free GiB
WARM_NQ = (1024, 2048, 3072, 4096, 4632, 4712, 6144, 7680, 8192)
WARM_NKV = (8192, 16384, 33792, 49152, 62932, 66048)


def warm_up(device):
    """Run the prefill once per (n_q, n_kv) of the grid above (n_kv >= n_q) on zeroed rows, building every variant
    those shapes take before serving. Returns how many calls it made."""
    calls = 0
    for n_kv in WARM_NKV:
        k = torch.zeros((n_kv, N_HEADS, QK_DIM), dtype=torch.bfloat16, device=device)
        v = torch.zeros((n_kv, N_HEADS, V_DIM), dtype=torch.bfloat16, device=device)
        cu_k = torch.tensor([0, n_kv], dtype=torch.int32, device=device)
        for n_q in WARM_NQ:
            if n_q > n_kv:
                continue
            q = torch.zeros((n_q, N_HEADS, QK_DIM), dtype=torch.bfloat16, device=device)
            out = torch.empty((n_q, N_HEADS, V_DIM), dtype=torch.bfloat16, device=device)
            lse = torch.empty((n_q, N_HEADS), dtype=torch.float32, device=device)
            cu_q = torch.tensor([0, n_q], dtype=torch.int32, device=device)
            run(q=q, k=k, v=v, cu_seqlens_q=cu_q, qkv_fp8=True, causal=False, cu_seqlens_k=cu_k,
                sm_scale=QK_DIM**-0.5, output=out, lse=lse)  # fmt: skip
            calls += 1
        torch.cuda.synchronize(device)
        del k, v
    return calls
