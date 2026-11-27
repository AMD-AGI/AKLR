"""Probe kernels for gemm/correctness.md §6 (lines 188, 197): each thread gathers ROWS int32 rows (one dword each,
one 256 B line apart, so every load is its own cache line and goes to HBM after the flush) and stores their sum.
Row j of thread g is valid when ((g*7 + j*3) & 7) < kv: per lane, so a branch on it is divergent (kv a runtime
argument, so nothing folds; kv = 8 all rows valid, 4 half of them). Guards:
  if_inside   for j: if valid_j: acc += load(row_j)                 (value used inside each branch)
  if_after    for j: v_j = 0; if valid_j: v_j = load(row_j); acc = sum v_j after the last branch
  offset      off_j = valid_j ? row_j*256 : 0x7FFFFFFF under a descriptor bounded by the table's real size
              (out-of-range loads return 0)
  plain_real  no guard, descriptor bounded by the table's size (only right when every row is valid)
  plain_max   no guard, descriptor num_records = 0xFFFFFFFF
build(name, rows) -> launch(table_ptr, out_ptr, kv, n_threads, table_bytes, stream)"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from aiter.ops.flydsl.kernels import buffer_ops

BLOCK = 256
LINE_DW = 64  # dwords between two rows of one thread: 256 B


def VALID(g, j, kv):
    return ((g * 7 + j * 3) & 7) < kv


@functools.lru_cache(maxsize=None)
def build(guard: str, rows: int = 8):
    @flyc.kernel(name=f"guard_probe_{guard}_{rows}", known_block_size=[BLOCK, 1, 1])
    def probe(table: fx.Int64, out: fx.Int64, kv: fx.Int32, table_bytes: fx.Int32):
        if const_expr(guard == "plain_max"):
            rt = buffer_ops.create_buffer_resource_from_addr(table)
        else:
            rt = buffer_ops.create_buffer_resource_from_addr(table, num_records_bytes=table_bytes)
        ro = buffer_ops.create_buffer_resource_from_addr(out)
        g = fx.Int32(fx.block_idx.x * BLOCK + fx.thread_idx.x)
        base = g * (rows * LINE_DW)
        acc = fx.Int32(0)
        if const_expr(guard in ("plain_real", "plain_max")):
            for j in range_constexpr(rows):
                acc = acc + fx.Int32(buffer_ops.buffer_load(rt, base + j * LINE_DW, vec_width=1, dtype=fx.Int32))
        elif const_expr(guard == "offset"):
            for j in range_constexpr(rows):
                ok = VALID(g, j, kv)
                acc = acc + fx.Int32(buffer_ops.buffer_load(rt, base + j * LINE_DW, vec_width=1, dtype=fx.Int32,
                                                            mask=ok))
        elif const_expr(guard == "if_inside"):
            for j in range_constexpr(rows):
                if VALID(g, j, kv):
                    acc = acc + fx.Int32(buffer_ops.buffer_load(rt, base + j * LINE_DW, vec_width=1,
                                                                dtype=fx.Int32))
        elif const_expr(guard == "if_after"):
            vals = []
            for j in range_constexpr(rows):
                v = fx.Int32(0)
                if VALID(g, j, kv):
                    v = fx.Int32(buffer_ops.buffer_load(rt, base + j * LINE_DW, vec_width=1, dtype=fx.Int32))
                vals.append(v)
            for v in vals:
                acc = acc + v
        buffer_ops.buffer_store(acc, ro, g)

    @flyc.jit
    def launch(table: fx.Int64, out: fx.Int64, kv: fx.Int32, n_blocks: fx.Int32, table_bytes: fx.Int32,
               stream: fx.Stream):
        probe(table, out, kv, table_bytes).launch(grid=(fx.Int64(n_blocks), 1, 1), block=(BLOCK, 1, 1),
                                                  stream=stream)

    return launch
