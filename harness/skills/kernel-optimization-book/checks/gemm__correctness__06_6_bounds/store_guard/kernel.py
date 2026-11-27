"""Store-side probe for gemm/correctness.md §6 line 188: each thread stores ROWS int32 values (g*ROWS + j), one
256 B line apart, into a table; row j of thread g is valid when ((g*7 + j*3) & 7) < kv (per lane, divergent).
  store_if    if valid_j: store                       (software predicate: a branch per store)
  store_desc  offset = valid_j ? row offset : 0x7FFFFFFF under a descriptor bounded by the table size
              (buffer_store(mask=), dropped by the hardware)
build(guard) -> launch(table_ptr, kv, n_blocks, table_bytes, stream)"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from aiter.ops.flydsl.kernels import buffer_ops

BLOCK = 256
LINE_DW = 64
ROWS = 8


def VALID(g, j, kv):
    return ((g * 7 + j * 3) & 7) < kv


@functools.lru_cache(maxsize=None)
def build(guard: str):
    @flyc.kernel(name=f"store_guard_{guard}", known_block_size=[BLOCK, 1, 1])
    def probe(table: fx.Int64, kv: fx.Int32, table_bytes: fx.Int32):
        rt = buffer_ops.create_buffer_resource_from_addr(table, num_records_bytes=table_bytes)
        g = fx.Int32(fx.block_idx.x * BLOCK + fx.thread_idx.x)
        base = g * (ROWS * LINE_DW)
        for j in range_constexpr(ROWS):
            val = g * ROWS + j
            if const_expr(guard == "store_if"):
                if VALID(g, j, kv):
                    buffer_ops.buffer_store(val, rt, base + j * LINE_DW)
            else:
                buffer_ops.buffer_store(val, rt, base + j * LINE_DW, mask=VALID(g, j, kv))

    @flyc.jit
    def launch(table: fx.Int64, kv: fx.Int32, n_blocks: fx.Int32, table_bytes: fx.Int32, stream: fx.Stream):
        probe(table, kv, table_bytes).launch(grid=(fx.Int64(n_blocks), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch
