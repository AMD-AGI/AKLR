"""int32 element-wise @flyc.jit kernel: y[i] = bump(x[i]); bump is a plain helper read as a module global from
another directory (module ``kb10_helper``). The kernel source never changes between versions."""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, rocdl
from flydsl.expr.typing import T

from kb10_helper import bump

N = 2048


def _rsrc(tensor):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=N * 4)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


@flyc.kernel(known_block_size=[256, 1, 1])
def elem_kernel(X: fx.Tensor, Y: fx.Tensor):
    rx = _rsrc(X)
    ry = _rsrc(Y)
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    off = fx.arith.unwrap(i * 4)
    zero = fx.arith.unwrap(fx.arith.constant(0))
    v = rocdl.raw_ptr_buffer_load(T.i32, rx, off, zero, aux=0)
    w = bump(v)
    rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(w), ry, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))


@flyc.jit
def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
    elem_kernel(X, Y).launch(grid=(N // 256, 1, 1), block=(256, 1, 1), stream=stream)
