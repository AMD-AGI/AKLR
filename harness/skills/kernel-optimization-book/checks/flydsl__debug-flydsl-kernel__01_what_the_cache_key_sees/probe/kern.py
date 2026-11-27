"""Probe kernels: y[i] = x[i] + V (int32), V read at trace time from one of several sources."""
import os
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, rocdl
from flydsl.expr.typing import T

import kbprobe_helper            # lives in another directory (written by the check); read as a module global
from kbprobe_helper import helper_value, HelperCls

N = 2048


def _rsrc(tensor):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=N * 4)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _body(X, Y, value):
    rx, ry = _rsrc(X), _rsrc(Y)
    off = fx.arith.unwrap((fx.block_idx.x * 256 + fx.thread_idx.x) * 4)
    zero = fx.arith.unwrap(fx.arith.constant(0))
    v = rocdl.raw_ptr_buffer_load(T.i32, rx, off, zero, aux=0)
    w = v + arith.constant(int(value))
    rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(w), ry, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))


def make(source, cfg):
    """source: dict | scalar | env_own | helper_global | helper_attr | helper_class. Returns (launch, setter)."""
    v = cfg["v"]

    def get():
        if source == "dict":
            return cfg["v"]
        if source == "scalar":
            return v
        if source == "env_own":
            return int(os.environ["KBPROBE_V"])
        if source == "helper_global":
            return helper_value()
        if source == "helper_attr":
            return kbprobe_helper.helper_value()
        if source == "helper_class":
            return HelperCls().value()
        raise ValueError(source)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def probe_kernel(X: fx.Tensor, Y: fx.Tensor):
        _body(X, Y, get())

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
        probe_kernel(X, Y).launch(grid=(N // 256, 1, 1), block=(256, 1, 1), stream=stream)

    def set_scalar(new):
        nonlocal v
        v = new

    return launch, set_scalar
