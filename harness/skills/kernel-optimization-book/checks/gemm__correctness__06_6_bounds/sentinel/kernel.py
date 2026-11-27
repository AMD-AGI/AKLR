"""Probe kernels for gemm/correctness.md §6 lines 188 and 193: one wave of 64 lanes on a uint8 buffer.
  store(desc, how): lane l stores byte 0x5A at element l with
      how = "mask"  buffer_store(mask=False): aiter's buffer_ops turns the offset into 0x7FFFFFFF
      how = "oob"   element index nbytes + l (past the bound), no mask
  load(desc, how):  lane l loads byte l the same two ways and stores it as int32 into out[l]
  desc = "max" (num_records 0xFFFFFFFF, create_buffer_resource_from_addr without a size) or "real" (num_records =
  nbytes, the bytes the view stands for)."""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from aiter.ops.flydsl.kernels import buffer_ops


def _rsrc(base, desc, nbytes):
    if const_expr(desc == "max"):
        return buffer_ops.create_buffer_resource_from_addr(base)
    return buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=nbytes)


@functools.lru_cache(maxsize=None)
def build(kind: str, desc: str, how: str):
    @flyc.kernel(name=f"sentinel_{kind}_{desc}_{how}", known_block_size=[64, 1, 1])
    def probe(base: fx.Int64, out: fx.Int64, nbytes: fx.Int32):
        r = _rsrc(base, desc, nbytes)
        lane = fx.Int32(fx.thread_idx.x)
        off = lane
        if const_expr(how == "oob"):
            off = lane + nbytes
        if const_expr(kind == "store"):
            if const_expr(how == "mask"):
                buffer_ops.buffer_store(fx.Int8(0x5A), r, off, mask=lane < fx.Int32(0))
            else:
                buffer_ops.buffer_store(fx.Int8(0x5A), r, off)
        else:
            ro = buffer_ops.create_buffer_resource_from_addr(out)
            if const_expr(how == "mask"):
                v = buffer_ops.buffer_load(r, off, vec_width=1, dtype=fx.Int8, mask=lane < fx.Int32(0))
            else:
                v = buffer_ops.buffer_load(r, off, vec_width=1, dtype=fx.Int8)
            buffer_ops.buffer_store(fx.Int32(fx.Int8(v)), ro, lane)

    @flyc.jit
    def launch(base: fx.Int64, out: fx.Int64, nbytes: fx.Int32, stream: fx.Stream):
        probe(base, out, nbytes).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch
