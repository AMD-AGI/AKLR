"""int32 @flyc.jit probe kernel that stages through LDS: y[b*256+t] = x[b*256+255-t] + 1.
The LDS buffer is LDS_BYTES bytes (env, read at import), static (SharedAllocator()) or dynamic
(SharedAllocator(static=False), LDS_STATIC=0); each thread writes and reads at the buffer's far end, so the whole
allocation is live and cannot be shrunk by the compiler."""
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

N = 16384
NB = int(os.environ["LDS_BYTES"])
STATIC = os.environ.get("LDS_STATIC", "1") == "1"


def _rsrc(tensor):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=N * 4)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


@fx.struct
class Shared:
    t: fx.Array[fx.Int32, NB // 4, 16]


def _lds(base, byte_offset):
    ptr_ty = fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4)
    b = fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 4), fx.Int32(base))
    return fx.recast_iter(ptr_ty, fx.add_offset(b, byte_offset))


@flyc.kernel(known_block_size=[256, 1, 1])
def lds_kernel(X: fx.Tensor, Y: fx.Tensor):
    rx = _rsrc(X)
    ry = _rsrc(Y)
    tid = fx.Int32(fx.thread_idx.x)
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    j = fx.block_idx.x * 256 + (255 - fx.thread_idx.x)
    zero = fx.arith.unwrap(fx.arith.constant(0))
    v = rocdl.raw_ptr_buffer_load(T.i32, rx, fx.arith.unwrap(j * 4), zero, aux=0)
    lds = fx.SharedAllocator(static=STATIC).allocate(Shared).peek()
    base = fx.Int32(fx.ptrtoint(lds.t.ptr))
    far = fx.Int32(NB - 1024)
    fx.ptr_store(fx.Int32(v) + fx.Int32(1), _lds(base, far + tid * fx.Int32(4)))
    gpu.barrier()
    w = fx.ptr_load(_lds(base, far + (fx.Int32(255) - tid) * fx.Int32(4)))
    w = fx.ptr_load(_lds(base, far + tid * fx.Int32(4)))
    rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(w), ry, fx.arith.unwrap(i * 4), zero,
                                aux=ir.IntegerAttr.get(T.i32, 0))


@flyc.jit
def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
    lds_kernel(X, Y).launch(grid=(N // 256, 1, 1), block=(256, 1, 1), stream=stream)
