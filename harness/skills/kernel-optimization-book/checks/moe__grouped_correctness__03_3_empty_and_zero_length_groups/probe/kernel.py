"""A minimal grouped load through per-tile buffer descriptors, to measure what the record count does for an
empty group (kernel optimization book, moe/grouped_correctness.md section 3).

Each workgroup is one tile of one group. Group g owns CAP*OUT dwords of ``Data``; tile t of it starts at dword
t*TILE and its descriptor's record count is ``M_g*OUT - t*TILE`` dwords (i32), as a variable-K wgrad computes it
per tile. Every lane loads one dword of the tile through that descriptor and stores it to ``Out``. MODE:
  0  the i32 count is widened to i64 and handed to the descriptor as is (no clamp)
  1  unsigned minimum against 0xFFFFFFFF only (the faulting form)
  2  signed maximum against 0 first, then the unsigned minimum (the fix)
"""

import functools

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl._mlir.dialects import arith as std_arith


def _ptr(addr):
    return fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4), fx.Int64(addr))


@flyc.kernel
def _probe(Data: fx.Int64, Counts: fx.Int64, Out: fx.Int64, MODE: fx.Constexpr[int], OUT: fx.Constexpr[int],
           TILE: fx.Constexpr[int], TILES: fx.Constexpr[int], CAP: fx.Constexpr[int]):
    tid = fx.Int32(fx.thread_idx.x)
    bid = fx.Int32(fx.block_idx.x)
    group = bid // TILES
    tile = bid % TILES
    m_g = fx.ptr_load(fx.add_offset(_ptr(Counts), group))
    records = m_g * OUT - tile * TILE                       # dwords, negative for an empty group past tile 0
    nbytes = fx.arith.unwrap(fx.Int64(records) * 4)
    if fx.const_expr(MODE == 2):
        nbytes = std_arith.MaxSIOp(nbytes, fx.arith.unwrap(fx.Int64(0))).result
    if fx.const_expr(MODE >= 1):
        nbytes = std_arith.MinUIOp(nbytes, fx.arith.unwrap(fx.Int64(0xFFFFFFFF))).result
    base = Data + (fx.Int64(group) * (CAP * OUT) + fx.Int64(tile) * TILE) * 4
    rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(_ptr(base), num_records_bytes=fx.Int64(nbytes)))
    value = fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, rsrc, tid * 4, fx.Int32(0), 0))
    fx.ptr_store(value, fx.add_offset(_ptr(Out), bid * TILE + tid))


@functools.lru_cache(maxsize=None)
def _build(mode, out, tile, tiles, cap, groups):
    @flyc.jit
    def launch(Data: fx.Int64, Counts: fx.Int64, Out: fx.Int64, stream: fx.Stream):
        _probe(Data, Counts, Out, mode, out, tile, tiles, cap).launch(grid=(groups * tiles,), block=(tile,),
                                                                      stream=stream)
    return launch


def run(data, counts, out, *, mode, OUT, TILE, CAP, TILES=None):
    """``data``: int32 [G, CAP*OUT]; ``counts``: int32 [G] rows per group (M_g <= CAP); ``out``: int32
    [G, TILES*TILE] with TILES = CAP*OUT // TILE unless given (TILES*TILE <= CAP*OUT)."""
    groups = int(counts.shape[0])
    tiles = TILES or CAP * OUT // TILE
    _build(mode, OUT, TILE, tiles, CAP, groups)(data.data_ptr(), counts.data_ptr(), out.data_ptr(),
                                                fx.Stream(torch.cuda.current_stream()))


@flyc.kernel
def _probe_helper(Data: fx.Int64, Counts: fx.Int64, Out: fx.Int64, OUT: fx.Constexpr[int], TILE: fx.Constexpr[int],
                  TILES: fx.Constexpr[int], CAP: fx.Constexpr[int]):
    from aiter.ops.flydsl.kernels import buffer_ops
    tid = fx.Int32(fx.thread_idx.x)
    bid = fx.Int32(fx.block_idx.x)
    group = bid // TILES
    tile = bid % TILES
    m_g = fx.ptr_load(fx.add_offset(_ptr(Counts), group))
    records = m_g * OUT - tile * TILE
    base = Data + (fx.Int64(group) * (CAP * OUT) + fx.Int64(tile) * TILE) * 4
    rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(base), num_records_bytes=fx.Int64(records) * 4)
    value = fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, rsrc, tid * 4, fx.Int32(0), 0))
    fx.ptr_store(value, fx.add_offset(_ptr(Out), bid * TILE + tid))


@functools.lru_cache(maxsize=None)
def _build_helper(out, tile, tiles, cap, groups):
    @flyc.jit
    def launch(Data: fx.Int64, Counts: fx.Int64, Out: fx.Int64, stream: fx.Stream):
        _probe_helper(Data, Counts, Out, out, tile, tiles, cap).launch(grid=(groups * tiles,), block=(tile,),
                                                                       stream=stream)
    return launch


def run_helper(data, counts, out, *, OUT, TILE, CAP, TILES=None):
    """As ``run``, the descriptor built by aiter's shared helper from the runtime record count."""
    groups = int(counts.shape[0])
    tiles = TILES or CAP * OUT // TILE
    _build_helper(OUT, TILE, tiles, CAP, groups)(data.data_ptr(), counts.data_ptr(), out.data_ptr(),
                                                 fx.Stream(torch.cuda.current_stream()))
