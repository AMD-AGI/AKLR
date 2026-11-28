"""bf16 GEMM family out = a @ b.T (+ bias).

Small-m shapes with n = 3648, k = 7168 run a FlyDSL split-K kernel in one launch: A and B tiles stream into
XOR-swizzled LDS rings through buffer_load ... lds DMA, MFMA 16x16x32 accumulates in fp32, every split stores its fp32
partial plane, and the split that arrives last on a launch-tagged per-tile counter sums the planes in split order and
rounds once to bf16 (no workgroup waits on another). The large-m shapes in _TILED (among them every m = 7680, 8192,
10240, 16384 shape of n x k = 6288/3648/3584 x 7168, 7168 x 1536/768, 2304 x 1536 and 3072 x 512) run tiled.py's four-wave tile, up to 352x256 or 384x192 outputs per workgroup, with the tile per shape
chosen so the tile count fills the CUs' rounds (persistent on whole rounds of tiles of at most 64 accumulator
fragments per wave, K split two ways below half a round). n = 1536, k = 7168 reads m at run time at every m from 1 to 16384, on one of a few tile classes picked by m
and all built by warm_up: up to m = 512 skw.py's per-wave LDS rings with K split across waves and workgroups and
folded inside the launch in a fixed order (_SKW_CLASSES), above it tiled.py with rows past m masked (_RT_CLASSES).
m = 893, k = 1536 runs hgemm.py's two-workgroups-per-CU tile; every other shape runs the split-K kernel at a default
configuration (_default_cfg). Every compute path is FlyDSL.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

from .hgemm import compiled as _hgemm
from .skw import launcher as _skw
from .tiled import compiled as _tiled

# (m, n, k) -> (tile_m, tile_n, m_waves, n_waves, stages, split_k, b_policy)
_CONFIGS = {
    (320, 3648, 7168): (128, 192, 2, 4, 3, 4, "sc0"),
    (400, 3648, 7168): (160, 192, 2, 4, 3, 4, "sc0"),
    (480, 3648, 7168): (160, 192, 2, 4, 3, 4, "sc0"),
    (520, 3648, 7168): (96, 192, 2, 4, 4, 2, "sc0"),
    (600, 3648, 7168): (160, 192, 2, 4, 3, 3, "sc0"),
}

# (m, n, k) -> tiled.py's four-wave tile: BM x BN tiles in groups of GROUP_N column (ROW_GROUPS: row) blocks; SPLIT 2
# below half a round; past 64 accumulator fragments, next fragments read late (LATE_READS), one tile per workgroup on
# whole rounds (ONE_TILE), and at 88 fragments A rows read JIT_A rows ahead of their MFMAs; PF: K block kb + PF is
# prefetched into L2 while block kb computes; XFER: a persistent walk's tile entry waits for its first stage, not for
# the previous tile's C stores; C_AUX: the C store cache policy (default nt; 16: sc1, where a short-K tile's store
# burst drains faster); A3: A streams through a three-stage LDS ring, two K steps ahead of its MFMAs; B3: the same
# for B; KROT: the XCDs start K at KROT points spread over K, so they miss on a B block at different times; EARLY with EPF=1: the epilogue goes out one fragment row at a time, all
# but the last rows' under the last half K step's MFMAs; DMA_FRONT=2: on a persistent walk, the next tile's first
# stage loads go out in that half before the first early stores, not queued behind them; STAGGER: part of the first
# round's workgroups start STAG_N x s_sleep STAGGER late (STAG_MODE 0: every other one per XCD; 1: 4 per XCD), so
# their C store bursts fall apart from the others'
_TILED = {
    (2048, 3648, 7168): dict(BM=256, BN=256, GROUP_N=5, SPLIT=2),
    (2732, 6016, 7168): dict(BM=320, BN=224, GROUP_N=9),
    (2732, 6144, 7168): dict(BM=288, BN=256, GROUP_N=4),
    (2732, 7168, 1536): dict(BM=320, BN=256, GROUP_N=4, LATE_READS=8),
    (2732, 7168, 3584): dict(BM=320, BN=256, GROUP_N=4, LATE_READS=8),
    (2732, 7168, 4224): dict(BM=320, BN=256, GROUP_N=4),
    (9397, 2112, 7168): dict(BM=224, BN=352, GROUP_N=6, LATE_READS=4),
    (9397, 6016, 7168): dict(BM=224, BN=256, GROUP_N=3, ROW_GROUPS=True),
    (9397, 6144, 7168): dict(BM=320, BN=256, GROUP_N=6),
    (9397, 7168, 3584): dict(BM=352, BN=256, GROUP_N=4, LATE_READS=4, JIT_A=2),
    (9397, 7168, 4224): dict(BM=352, BN=256, GROUP_N=7, JIT_A=2),
    (16384, 6144, 7168): dict(BM=320, BN=256, GROUP_N=6),
    (16384, 7168, 3584): dict(BM=256, BN=256, GROUP_N=7),
    (16384, 7168, 4224): dict(BM=256, BN=256, GROUP_N=7),
    (16384, 8448, 7168): dict(BM=256, BN=352, GROUP_N=3, ONE_TILE=True, JIT_A=2),
}
_TILED.update({
    (7680, 6288, 7168): dict(BM=256, BN=256, GROUP_N=5, ONE_TILE=True, B3=1, EARLY=2, EPF=1),
    (8192, 6288, 7168): dict(BM=224, BN=320, GROUP_N=5, LATE_READS=8, KROT=2, EARLY=2, EPF=1, C_AUX=0),
    (10240, 6288, 7168): dict(BM=256, BN=256, GROUP_N=5, KROT=2, EARLY=2, EPF=1),
    (16384, 6288, 7168): dict(BM=256, BN=320, GROUP_N=5, LATE_READS=8, ONE_TILE=True, C_AUX=0, KROT=2, EARLY=2, EPF=1),
    (7680, 3648, 7168): dict(BM=256, BN=224, GROUP_N=3, ROW_GROUPS=True, B3=1, EARLY=2, EPF=1),
    (8192, 3648, 7168): dict(BM=256, BN=256, GROUP_N=5, EARLY=2, EPF=1),
    (10240, 3648, 7168): dict(BM=256, BN=320, GROUP_N=6, LATE_READS=8, KROT=2, EARLY=2, EPF=1),
    (16384, 3648, 7168): dict(BM=256, BN=320, GROUP_N=6, LATE_READS=8, ONE_TILE=True, KROT=2, EARLY=2, EPF=1),
    (7680, 3584, 7168): dict(BM=224, BN=256, GROUP_N=7, A3=1, KROT=4, EARLY=2, EPF=1),
    (8192, 3584, 7168): dict(BM=256, BN=224, GROUP_N=8, ONE_TILE=True, C_AUX=0, A3=1, KROT=2, EARLY=2, EPF=1),
    (10240, 3584, 7168): dict(BM=320, BN=224, GROUP_N=8, LATE_READS=8, ONE_TILE=True, C_AUX=0, KROT=4, EARLY=2, EPF=1),
    (16384, 3584, 7168): dict(BM=320, BN=256, GROUP_N=7, LATE_READS=8, KROT=8, EARLY=2, EPF=1, C_AUX=16),
    (8192, 1536, 7168): dict(BM=256, BN=192, GROUP_N=8, ONE_TILE=True, A3=1, KROT=4),
    (10240, 1536, 7168): dict(BM=256, BN=256, GROUP_N=6, A3=1, KROT=4),
    (7680, 7168, 1536): dict(BM=288, BN=256, GROUP_N=7, LATE_READS=8, KROT=8, EARLY=2, EPF=1),
    (8192, 7168, 1536): dict(BM=320, BN=256, GROUP_N=7, LATE_READS=8, KROT=8, EARLY=2, EPF=1),
    (10240, 7168, 1536): dict(BM=256, BN=224, GROUP_N=4, C_AUX=0, KROT=4, EARLY=2, EPF=1, DMA_FRONT=2, STAGGER=127),
    (16384, 7168, 1536): dict(BM=256, BN=256, GROUP_N=7, C_AUX=16, KROT=4, EARLY=2, EPF=1, DMA_FRONT=2),
    (7680, 7168, 768): dict(BM=288, BN=256, GROUP_N=7, LATE_READS=8, KROT=4, EARLY=2, EPF=1),
    (8192, 7168, 768): dict(BM=320, BN=256, GROUP_N=4, LATE_READS=8, C_AUX=16, EARLY=2, EPF=1, STAGGER=127, STAG_MODE=1),
    (10240, 7168, 768): dict(BM=288, BN=256, GROUP_N=7, LATE_READS=8, KROT=4, EARLY=2, EPF=1),
    (16384, 7168, 768): dict(BM=256, BN=256, GROUP_N=7, EARLY=2, EPF=1, DMA_FRONT=2, STAGGER=127, STAG_N=2),
    (7680, 2304, 1536): dict(BM=288, BN=256, GROUP_N=3, LATE_READS=8, KROT=8, EARLY=2, EPF=1),
    (8192, 2304, 1536): dict(BM=256, BN=288, GROUP_N=4, LATE_READS=8, C_AUX=0, KROT=4, EARLY=2, EPF=1),
    (10240, 2304, 1536): dict(BM=256, BN=192, GROUP_N=4, C_AUX=0, A3=1, KROT=8, EARLY=2, EPF=1, STAGGER=127, STAG_MODE=1),
    (16384, 2304, 1536): dict(BM=256, BN=288, GROUP_N=4, LATE_READS=8, ONE_TILE=True, C_AUX=0, KROT=4, EARLY=2, EPF=1),
    (7680, 3072, 512): dict(BM=192, BN=256, GROUP_N=6, C_AUX=16, A3=1, EARLY=2, EPF=1),
    (8192, 3072, 512): dict(BM=256, BN=192, GROUP_N=8, ONE_TILE=True, C_AUX=16, A3=1, EARLY=2, EPF=1),
    (10240, 3072, 512): dict(BM=256, BN=256, GROUP_N=6, C_AUX=16, EARLY=2, EPF=1, STAGGER=127, STAG_MODE=1),
    (16384, 3072, 512): dict(BM=256, BN=256, GROUP_N=6, ONE_TILE=True, C_AUX=16, EARLY=2, EPF=1),
})

# n = 1536, k = 7168 at every m from 1 to 16384, m read at run time on one compiled tile class per m range (cap,
# tile), all built by warm_up. Up to _SKW_HI: skw.py's per-wave LDS rings, the arguments of skw.launcher; above:
# tiled.py with rows past m masked, each class's tile count within one round of the CUs at its cap
_RT_SHAPE = (1536, 7168)
_SKW_CLASSES = (
    (16, dict(TM=16, TN=32, W=2, S=4, R=8, NT=1, FM=1, BF=1, IL=1)),
    (24, dict(TM=32, TN=32, W=4, S=4, R=5, NT=1, BF=1, TL=24, IL=1, XM=1)),
    (32, dict(TM=32, TN=32, W=4, S=4, R=5, NT=1, BF=1, IL=1, XM=1)),
    (64, dict(TM=32, TN=48, W=4, S=4, R=3, MT=2, BF=1, IL=1, XM=1)),
    (128, dict(TM=64, TN=48, W=4, S=4, R=2, MT=2, BF=1, IL=1, XM=1)),
    (160, dict(TM=80, TN=48, W=4, S=4, R=2, MT=2, BF=1, IL=1, XM=1)),
    (192, dict(TM=96, TN=48, W=4, S=4, R=2, MT=2, BF=1, IL=1, XM=1)),
    (256, dict(TM=64, TN=96, W=4, S=4, R=2, MT=4, IL=1, XM=1)),
    (384, dict(TM=96, TN=48, W=4, S=2, R=2, MT=4, BF=1, IL=1, XM=1)),
    (512, dict(TM=64, TN=96, W=4, S=2, R=2, MT=8, IL=1, XM=1)),
)
_SKW_HI = _SKW_CLASSES[-1][0]
_RT_LO, _RT_HI = _SKW_HI + 1, 16384
_RT_CLASSES = (
    (1024, dict(BM=128, BN=96, GROUP_N=4, SPLIT=2, A3=1, B3=1, TAIL_LIN=1)),
    (1280, dict(BM=128, BN=128, GROUP_N=4, SPLIT=2, A3=1, B3=1, TAIL_LIN=2)),
    (1536, dict(BM=96, BN=192, GROUP_N=4, SPLIT=2, A3=1, B3=1, TAIL_LIN=1)),
    (2048, dict(BM=128, BN=192, GROUP_N=4, SPLIT=2, A3=1, B3=1, TAIL_LIN=2)),
    (2560, dict(BM=160, BN=192, GROUP_N=4, SPLIT=2, A3=1, B3=1, TAIL_LIN=2)),
    (3072, dict(BM=192, BN=192, GROUP_N=4, SPLIT=2, A3=1, B3=1, TAIL_LIN=1)),
    (3584, dict(BM=224, BN=96, GROUP_N=4, A3=1, KROT=4)),
    (4096, dict(BM=128, BN=192, GROUP_N=4, LATE_READS=8, A3=1, B3=1, KROT=8)),
    (5120, dict(BM=160, BN=192, GROUP_N=4, LATE_READS=8, A3=1, B3=1, KROT=8, EARLY=2, EPF=1)),
    (6144, dict(BM=192, BN=192, GROUP_N=4, LATE_READS=8, A3=1, KROT=4, EARLY=2, EPF=1)),
    (6720, dict(BM=160, BN=256, GROUP_N=6, LATE_READS=8, A3=1, KROT=8, EARLY=2, EPF=1)),
    (8064, dict(BM=192, BN=256, GROUP_N=6, LATE_READS=8, A3=1, KROT=4, EARLY=2, EPF=1, C_AUX=16, REM_LAST=1)),
    (8192, dict(BM=256, BN=192, GROUP_N=8, A3=1, KROT=2, C_AUX=0, EARLY=2, EPF=1)),
    (9408, dict(BM=224, BN=256, GROUP_N=3, A3=1, KROT=4, EARLY=2, EPF=1)),
    (10240, dict(BM=256, BN=256, GROUP_N=3, A3=1, KROT=4, EARLY=2, EPF=1)),
    (12288, dict(BM=192, BN=384, GROUP_N=2, LATE_READS=8, KROT=4)),
    (14336, dict(BM=224, BN=384, GROUP_N=2, LATE_READS=8, KROT=4, EARLY=2, EPF=1)),
    (16384, dict(BM=256, BN=192, GROUP_N=8, A3=1, KROT=2, C_AUX=0, EARLY=2, EPF=1)),
)


def _skw_class(m):
    for cap, cfg in _SKW_CLASSES:
        if m <= cap:
            return _skw(**cfg)
    raise ValueError(m)


def _rt_class(m):
    for i, (cap, _cfg) in enumerate(_RT_CLASSES):
        if m <= cap:
            return i
    raise ValueError(m)


@functools.cache
def _rt_kernel(idx):
    """Class idx's kernel (built once for every m of its range), its workspace size and its grid per m."""
    cap, cfg = _RT_CLASSES[idx]
    n, k = _RT_SHAPE
    fn, ws_numel = _tiled(cap, n, k, **cfg, RT=True)
    return fn, ws_numel, cfg["BM"], (n // cfg["BN"]) * cfg.get("SPLIT", 1)


def warm_up(device):
    """Build every class any m from 1 to 16384 reaches (an skw class compiles on its first launch: one launch here on
    scratch tensors)."""
    n, k = _RT_SHAPE
    with torch.cuda.device(device):
        cap = _SKW_HI
        a = torch.zeros((cap, k), dtype=torch.bfloat16, device=device)
        b = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
        c = torch.empty((cap, n), dtype=torch.bfloat16, device=device)
        for cap, cfg in _SKW_CLASSES:
            _skw(**cfg)(a, b, c, cap)
        for idx in range(len(_RT_CLASSES)):
            _rt_kernel(idx)


RANGE_SAFE = True

# (m, n, k) -> hgemm.py's tile arguments: (tile_m, tile_n, tile_k, stages, m_waves, n_waves, C store cache policy)
_HGEMM = {
    (893, 7168, 1536): (128, 128, 64, 2, 2, 2, 2),
}

_SC01 = 17  # sc0 | sc1: device-coherent access past the non-coherent caches
_CNT_LINE = 128  # bytes per tile counter: one cache line each
_TAG_MUL = 0x9E3779B97F4A7C15  # odd: mixes the queue address into the dispatch id
_TAG_MASK = (1 << 55) - 1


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
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _bload(res_ty, rsrc, byte_off, aux=0):
    return rocdl_d.RawPtrBufferLoadOp(res_ty, rsrc, _as_i32(byte_off), fx.arith.constant(0), aux=_aux(aux)).result


def _bstore(data, rsrc, byte_off, aux=0):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data), rsrc, _as_i32(byte_off), fx.arith.constant(0), aux=_aux(aux)
    )


def _lds_ptr(addr_i64):
    v = fx.arith.unwrap(addr_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    i8 = ir.IntegerType.get_signless(8)
    if byte_offset is None:
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [int(static_byte_offset)], i8, None).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], i8, None).result


def _i64c(v):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, v)).result


@functools.cache
def _build(m, n, k, BM, BN, WM, WN, STAGES, SPLIT, BPOL, BK=64):
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    assert MS * 16 * WM == BM and NS * 16 * WN == BN
    NF = MS * NS
    N_BLOCKS = n // BN
    assert N_BLOCKS * BN == n
    M_BLOCKS = (m + BM - 1) // BM
    TILES = M_BLOCKS * N_BLOCKS
    assert k % BK == 0
    KBLK = k // BK
    LOOPS = KBLK // SPLIT
    REM = KBLK % SPLIT
    assert LOOPS >= STAGES >= 2
    K_STEPS = BK // 32
    KV = BK // 8
    A_CH = BM * KV
    B_CH = BN * KV
    C_CH = BM * BN // 8
    A_DMA = (A_CH + THREADS - 1) // THREADS
    B_DMA = (B_CH + THREADS - 1) // THREADS
    C_VECS = (C_CH + THREADS - 1) // THREADS
    for ch in (A_CH, B_CH, C_CH):
        assert ch % 64 == 0 and ch >= THREADS
    A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // 64
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // 64
    WAIT = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_DMA + B_DMA) < 63
    C_XV = BN // 8
    PART = BM * BN
    PROD = TILES * SPLIT
    plane_bytes = SPLIT * TILES * PART * 4
    ws_bytes = plane_bytes + TILES * _CNT_LINE
    ws_numel = ws_bytes // 4
    GRID = (TILES, SPLIT, 1)

    AS_ELEMS = STAGES * BM * BK
    BS_ELEMS = STAGES * BN * BK
    CS_ELEMS = BM * BN
    FLAG_ELEM = max(AS_ELEMS + BS_ELEMS, CS_ELEMS)
    LDS_ELEMS = FLAG_ELEM + 64

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_family_splitk(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        w_rsrc = _rsrc(W, ws_bytes)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        c_lds_ptr = a_lds_ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))
        flag_lds = _gep(_lds_ptr(a_lds_i64), static_byte_offset=FLAG_ELEM * 2)

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        s_idx = fx.block_idx.y
        # (tile, split) pairs dispatch round-robin over 8 XCDs: each XCD takes a contiguous tile-major run, so the
        # splits of one tile start together on one XCD and reach the fold at about the same time
        lin = bid + s_idx * TILES
        x_q, x_r = PROD // 8, PROD % 8
        xcd = lin % 8
        logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + lin // 8
        s_idx = logical % SPLIT
        tile_id = logical // SPLIT
        # tiles that share a B column strip are adjacent, so they land on one XCD
        block_n = tile_id // M_BLOCKS
        block_m = tile_id % M_BLOCKS
        m_off = block_m * BM
        n_off = block_n * BN
        if const_expr(REM == 0):
            ks_begin = _as_i32(s_idx * (LOOPS * BK))
            n_iter = LOOPS - (STAGES - 1)
        else:
            # the first REM splits take one extra k-block
            s_i = fx.Int32(s_idx)
            ks_begin = _as_i32((s_i * LOOPS + arith.select(s_i < fx.Int32(REM), s_i, fx.Int32(REM))) * BK)
            n_iter = arith.index_cast(
                T.index, _as_i32(arith.select(s_i < fx.Int32(REM), fx.Int32(LOOPS + 1), fx.Int32(LOOPS)) - fx.Int32(STAGES - 1))
            )

        def kpos(j):
            return ks_begin + _as_i32(fx.Int32(j) * BK)

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16)))
        wid_s = None
        if const_expr(A_TAIL < WAVES or B_TAIL < WAVES):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True)

        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma_tile(rsrc, lds_i64, rows, row_off, row_lim, count, tail, k_off, stage, pol="sc0"):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = _as_i32(fx.Index(row) * fx.Index(k * 2)) + _as_i32(k_off * 2) + _as_i32(col_bytes)
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * fx.Index(rows * BK * 2)))
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        dma(rsrc, lds_p, goff, pol)
                else:
                    dma(rsrc, lds_p, goff, pol)

        def dma_a(k_off, stage):
            dma_tile(a_rsrc, a_lds_i64, BM, m_off, m if M_BLOCKS * BM > m else None, A_DMA, A_TAIL, k_off, stage)

        def dma_b(k_off, stage):
            dma_tile(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, B_TAIL, k_off, stage, BPOL)

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = fx.Int64(stage) * (rows * BK) + fx.Int64(row) * BK + fx.Int64(col_bytes // 2)
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def compute(stage, frags):
            s = fx.Index(stage)
            out = [x for x in frags]
            for kk in range_constexpr(K_STEPS):
                kcol = kk * 32 + frag_k
                b_fr = [lds_frag(b_lds_ptr, BN, s, warp_n + j * 16 + frag_r, kcol) for j in range_constexpr(NS)]
                a_fr = [lds_frag(a_lds_ptr, BM, s, warp_m + i * 16 + frag_r, kcol) for i in range_constexpr(MS)]
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0]
                        )
            return out

        def hot_loop_scheduler():
            for _ in range_constexpr(B_DMA + A_DMA):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(K_STEPS):
                for _ in range_constexpr(NS + MS):
                    rocdl.sched_dsrd(1)
                for _ in range_constexpr(MS):
                    rocdl.sched_mfma(NS)
            rocdl.sched_barrier(0)

        acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF

        def mainloop():
            for st in range_constexpr(STAGES - 1):
                dma_b(kpos(st), st)
                dma_a(kpos(st), st)
            rocdl.sched_barrier(0)
            init_state = [fx.Int32(0), arith.constant(0, index=True)] + acc0
            for bki, state in range(0, n_iter, 1, init=init_state):
                k_offset = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                nxt = (cur + 1) % STAGES
                wst = (cur + STAGES - 1) % STAGES
                barrier((STAGES - 2) * WAIT)
                dma_b(kpos(k_offset + (STAGES - 1)), wst)
                dma_a(kpos(k_offset + (STAGES - 1)), wst)
                new = compute(cur, frags)
                hot_loop_scheduler()
                results = yield [k_offset + fx.Int32(1), nxt] + new
            cur = fx.Index(results[1])
            m_frags = results[2:]
            for st in range_constexpr(STAGES - 1):
                barrier((STAGES - 2 - st) * WAIT)
                m_frags = compute(cur, m_frags)
                cur = (cur + 1) % STAGES
            return m_frags

        c_frags = mainloop()

        # fragment-major planes: (split, tile, wave, frag, lane) x f32x4
        frag_base = (tile_id * WAVES + wid) * NF

        def plane_off(sp, f):
            return ((sp * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16

        for f in range_constexpr(NF):
            _bstore(Vector(c_frags[f]), w_rsrc, plane_off(s_idx, f), _SC01)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        if tid == fx.Int32(0):
            # launch tag: dispatch id plus queue address bits (ids restart on another queue)
            did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
            qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
            qpi = llvm.PtrToIntOp(T.i64, qp).result
            tag = std_arith.AndIOp(
                std_arith.AddIOp(did, std_arith.MulIOp(qpi, _i64c(_TAG_MUL - (1 << 64))).result).result,
                _i64c(_TAG_MASK),
            ).result
            tag_base = std_arith.ShLIOp(tag, _i64c(8)).result
            wptr = fx.to_llvm_ptr(fx.get_iter(W))
            cnt_off = std_arith.ExtSIOp(T.i64, _as_i32(tile_id * _CNT_LINE + plane_bytes)).result
            cptr = _gep(wptr, cnt_off)
            cur = llvm.LoadOp(
                T.i64, cptr, alignment=8, ordering=llvm.AtomicOrdering.monotonic, syncscope="agent"
            ).result
            stale = std_arith.CmpIOp(
                std_arith.CmpIPredicate.ne, std_arith.ShRUIOp(cur, _i64c(8)).result, tag
            ).result
            # a word from another launch is reset to this launch's tag with count 0; a word that already holds the
            # tag is left alone (its expected value is one no tagged word can hold)
            expect = std_arith.SelectOp(stale, cur, _i64c(-1)).result
            llvm.cmpxchg(
                cptr,
                expect,
                tag_base,
                llvm.AtomicOrdering.monotonic,
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=8,
            )
            old = llvm.atomicrmw(
                llvm.AtomicBinOp.add,
                cptr,
                _i64c(1),
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=8,
            )
            last = std_arith.CmpIOp(
                std_arith.CmpIPredicate.eq, old, std_arith.OrIOp(tag_base, _i64c(SPLIT - 1)).result
            ).result
            llvm.StoreOp(std_arith.ExtUIOp(T.i32, last).result, flag_lds, alignment=4)
        gpu.barrier()
        is_last = fx.Int32(llvm.LoadOp(T.i32, flag_lds, alignment=4).result)

        def fold_sums(own_sp):
            sums = []
            for f in range_constexpr(NF):
                tot = None
                for sp in range_constexpr(SPLIT):
                    if const_expr(sp == own_sp):
                        v = Vector(c_frags[f])
                    else:
                        v = Vector(_bload(T.f32x4, w_rsrc, plane_off(fx.Int32(sp), f), _SC01))
                    tot = v if tot is None else tot + v
                sums.append(tot)
            return sums

        def write_c(sums):
            gpu.barrier()
            c_m = lane // 16 * 4
            c_n = lane % 16
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    cast = sums[i * NS + j].to(fx.BFloat16)
                    for e in range_constexpr(4):
                        row = warp_m + i * 16 + c_m + e
                        col = warp_n + j * 16 + c_n
                        fx.ptr_store(cast[e], c_lds_ptr + fx.Int64(row * BN + col))
            gpu.barrier()
            for i in range_constexpr(C_VECS):
                g = THREADS * i + tid
                r = g // C_XV
                cc = g % C_XV * 8
                row = m_off + r
                if const_expr(i == C_VECS - 1 and C_CH % THREADS != 0):
                    row = arith.select(g < fx.Int32(C_CH), fx.Int32(row), fx.Int32(m))
                if row < fx.Int32(m):
                    v = fx.ptr_load(c_lds_ptr + fx.Int64(r * BN + cc), result_type=bf16x8)
                    _bstore(v, c_rsrc, (row * n + n_off + cc) * 2)

        # one uniform branch per split index: the folder keeps its own partial in registers, reads the other
        # planes, and still adds in split order, so every folder produces the same bits
        sel = is_last * (fx.Int32(s_idx) + fx.Int32(1))
        for so in range_constexpr(SPLIT):
            if sel == fx.Int32(so + 1):
                write_c(fold_sums(so))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_family_splitk(A, B, C, W).launch(grid=GRID, block=(THREADS, 1, 1), stream=stream)

    return launch, ws_numel


@functools.cache
def _fits(m, n, k, BM, BN, WM, WN, STAGES, SPLIT, BK=64):
    """_build's own preconditions, checked without building."""
    threads = WM * WN * 64
    if BM % (16 * WM) or BN % (16 * WN) or n % BN or k % BK:
        return False
    if not k // BK // SPLIT >= STAGES >= 2:
        return False
    chans = (BM * BK // 8, BN * BK // 8, BM * BN // 8)
    if any(ch % 64 or ch < threads for ch in chans):
        return False
    dma = sum(-(-ch // threads) for ch in chans[:2])
    return (STAGES - 2) * dma < 63


def _default_cfg(m, n, k):
    """A split-K FlyDSL configuration for a shape _CONFIGS does not list: the smallest row tile that holds m, the
    widest column tile that divides n, and enough K splits to give each CU about one workgroup."""
    rows = [bm for bm in (16, 32, 64, 128) if bm >= min(m, 128)] or [128]
    for BM in rows + [32, 64, 128]:
        for BN, WN in ((64, 2), (128, 4), (48, 1), (32, 2), (16, 1)):
            tiles = (n // BN) * (-(-m // BM)) if n % BN == 0 else 0
            if not tiles:
                continue
            kblk = k // 64
            for SPLIT in sorted({max(1, min(8, 256 // tiles, kblk // 3)), 1}, reverse=True):
                for STAGES in (3, 2):
                    cfg = (BM, BN, 1, WN, STAGES, SPLIT, "sc0")
                    if _fits(m, n, k, *cfg[:6]):
                        return cfg
    raise NotImplementedError(f"no FlyDSL configuration for m={m} n={n} k={k}")


def _plan(m, n, k):
    cfg = _CONFIGS.get((m, n, k)) or _default_cfg(m, n, k)
    return _build(m, n, k, *cfg)


def run(*, a, b, trans_b, bias, out_dtype, out):
    plan = None
    tiled = None
    hgemm = None
    rt = None
    if (
        trans_b
        and bias is None
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        shape = (a.shape[0], b.shape[0], a.shape[1])
        if shape[1:] == _RT_SHAPE and 1 <= shape[0] <= _SKW_HI:
            _skw_class(shape[0])(a, b, out, shape[0])
            return
        if shape[1:] == _RT_SHAPE and _RT_LO <= shape[0] <= _RT_HI:
            rt = _rt_kernel(_rt_class(shape[0]))
        elif shape in _HGEMM:
            hgemm = _hgemm(*shape, *_HGEMM[shape])
        elif shape in _TILED:
            tiled = _tiled(*shape, **_TILED[shape])
        else:
            plan = _plan(*shape)
    if rt is not None:
        fn, ws_numel, bm, per_row_block = rt
        m = a.shape[0]
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
        fn(a, b, out, ws, m, (m + bm - 1) // bm * per_row_block, fx.Stream(torch.cuda.current_stream(a.device)))
        return
    if hgemm is not None:
        hgemm(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))
        return
    if tiled is not None:
        fn, ws_numel = tiled
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
        fn(a, b, out, ws, fx.Stream(torch.cuda.current_stream(a.device)))
        return
    if plan is None:
        # Every compute path is FlyDSL: inputs outside the contract this kernel serves (bf16, b given as (n, k),
        # contiguous, no bias) are not computed here.
        raise NotImplementedError("FlyDSL bf16 GEMM: needs bf16 contiguous a, b as (n, k), no bias")
    launch, ws_numel = plan
    ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
    launch(a, b, out, ws, stream=fx.Stream(torch.cuda.current_stream(a.device)))
