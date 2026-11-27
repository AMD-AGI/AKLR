"""Probe kernels for section "A bound or address baked from a host integer".

store2d: Y[r, c] = X[r, c] (int32, row-major, rows x cols), grid (cols/256, rows), one element a thread.
  mode "bound_dict":  num_records_bytes of Y's buffer resource read from a closure dict (cfg["bytes"]), stride traced
  mode "stride_dict": row stride of the store read from a closure dict (cfg["cols"]), bound traced (so a stale
                      stride past the end drops its stores instead of faulting)
  mode "traced":      stride and bound from the traced fx.Int32 arguments (the page's fix)
add_vec: Z = X + Y (int32), W elements a thread as W/4 dwordx4 loads per input, grid traced.
  width from a closure dict (cfg["w"]), a closure int, or a Constexpr argument.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, rocdl
from flydsl.expr.typing import T


def _rsrc(tensor, nbytes=None):
    if nbytes is None:
        buf = rocdl.make_buffer_tensor(tensor, max_size=True)
    else:
        buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=nbytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def make_store(mode, cfg):
    @flyc.kernel(known_block_size=[256, 1, 1])
    def store_kernel(X: fx.Tensor, Y: fx.Tensor, cols: fx.Int32, nbytes: fx.Int32):
        ry = _rsrc(Y, cfg["bytes"] if mode == "bound_dict" else nbytes)
        rx = _rsrc(X, nbytes)
        stride = cfg["cols"] if mode == "stride_dict" else cols
        col = fx.block_idx.x * 256 + fx.thread_idx.x
        # the load is indexed by the traced shape, the store by `stride`: a stale stride lands X's rows elsewhere
        src = fx.arith.unwrap((fx.block_idx.y * cols + col) * 4)
        off = fx.arith.unwrap((fx.block_idx.y * stride + col) * 4)
        zero = fx.arith.unwrap(fx.arith.constant(0))
        v = rocdl.raw_ptr_buffer_load(T.i32, rx, src, zero, aux=0)
        rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(v), ry, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, rows: fx.Int32, cols: fx.Int32, nbytes: fx.Int32, stream: fx.Stream):
        store_kernel(X, Y, cols, nbytes).launch(grid=(cols // 256, rows, 1), block=(256, 1, 1), stream=stream)

    return launch


def _add_body(X, Y, Z, w):
    rx, ry, rz = _rsrc(X), _rsrc(Y), _rsrc(Z)
    zero = fx.arith.unwrap(fx.arith.constant(0))
    base = (fx.block_idx.x * 256 + fx.thread_idx.x) * (w * 4)
    for j in range(w // 4):
        off = fx.arith.unwrap(base + j * 16)
        a = rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), rx, off, zero, aux=0)
        b = rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), ry, off, zero, aux=0)
        s = arith.addi(a, b) if hasattr(arith, "addi") else a + b
        rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(s), rz, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))


def make_add(source, cfg):
    w_scalar = cfg["w"]
    if source == "constexpr":
        @flyc.kernel(known_block_size=[256, 1, 1])
        def add_kernel(X: fx.Tensor, Y: fx.Tensor, Z: fx.Tensor, W: fx.Constexpr[int]):
            _add_body(X, Y, Z, W)

        @flyc.jit
        def launch(X: fx.Tensor, Y: fx.Tensor, Z: fx.Tensor, blocks: fx.Int32, W: fx.Constexpr[int],
                   stream: fx.Stream):
            add_kernel(X, Y, Z, W).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream)

        return lambda x, y, z, blocks, stream: launch(x, y, z, blocks, cfg["w"], stream)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def add_kernel(X: fx.Tensor, Y: fx.Tensor, Z: fx.Tensor):
        _add_body(X, Y, Z, cfg["w"] if source == "dict" else w_scalar)

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, Z: fx.Tensor, blocks: fx.Int32, stream: fx.Stream):
        add_kernel(X, Y, Z).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
