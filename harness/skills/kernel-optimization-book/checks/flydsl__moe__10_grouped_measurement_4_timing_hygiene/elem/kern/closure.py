"""The same int32 element-wise kernel, the increment read from a closure: a dict (cfg["d"]) or an int (d)."""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, rocdl
from flydsl.expr.typing import T

N = 2048


def _rsrc(tensor):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=N * 4)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def make_dict(cfg):
    @flyc.kernel(known_block_size=[256, 1, 1])
    def closure_kernel(X: fx.Tensor, Y: fx.Tensor):
        rx, ry = _rsrc(X), _rsrc(Y)
        off = fx.arith.unwrap((fx.block_idx.x * 256 + fx.thread_idx.x) * 4)
        zero = fx.arith.unwrap(fx.arith.constant(0))
        v = rocdl.raw_ptr_buffer_load(T.i32, rx, off, zero, aux=0)
        w = v + arith.constant(cfg["d"])
        rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(w), ry, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
        closure_kernel(X, Y).launch(grid=(N // 256, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def make_int(d):
    @flyc.kernel(known_block_size=[256, 1, 1])
    def closure_kernel(X: fx.Tensor, Y: fx.Tensor):
        rx, ry = _rsrc(X), _rsrc(Y)
        off = fx.arith.unwrap((fx.block_idx.x * 256 + fx.thread_idx.x) * 4)
        zero = fx.arith.unwrap(fx.arith.constant(0))
        v = rocdl.raw_ptr_buffer_load(T.i32, rx, off, zero, aux=0)
        w = v + arith.constant(d)
        rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(w), ry, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
        closure_kernel(X, Y).launch(grid=(N // 256, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
