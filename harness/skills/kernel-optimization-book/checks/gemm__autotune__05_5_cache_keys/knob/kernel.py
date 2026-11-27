"""A copy kernel with a build knob (POLICY: 0 stores x, 1 stores 2x), cached four ways, for check_1."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith
from flydsl.expr import rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
POLICY = 0  # a build knob read as a module global
N = 4096  # the size the module-level launchers are built for


def _body(policy):
    @flyc.kernel(known_block_size=[WARP, 1, 1])
    def copy_kernel(X: fx.Tensor, Y: fx.Tensor):
        xr = fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(X)))
        yr = fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(Y)))
        zero = arith.constant(0, type=T.i32)
        i = fx.block_idx.x * WARP + fx.thread_idx.x
        off = as_ir_value(fx.Int32(i * 4))
        v = rocdl.raw_ptr_buffer_load(T.f32, as_ir_value(xr), off, zero)
        if policy == 1:
            v = arith.addf(as_ir_value(v), as_ir_value(v))
        rocdl.raw_ptr_buffer_store(as_ir_value(v), as_ir_value(yr), off, zero)

    return copy_kernel


def _launcher(policy, n):
    kernel = _body(policy)

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
        kernel(X, Y).launch(grid=(n // WARP, 1, 1), block=(WARP, 1, 1), stream=stream)

    return launch


@functools.cache
def build_unkeyed(n):
    """The knob read from the global, the cache keyed on the shape only."""
    return flyc.compile(_launcher(POLICY, n))


@functools.cache
def build_keyed(n, policy):
    """The knob in the key."""
    return flyc.compile(_launcher(policy, n))


def call(compiled, x, y):
    compiled(x, y, stream=fx.Stream(torch.cuda.current_stream(x.device)))


# Module-level JitFunctions: under AKLR's launch cache (a package named _aklr_flydsl_*) a call is keyed on the
# arguments' signatures; the globals read while tracing are not in it.
@flyc.jit
def launch_global(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
    _body(POLICY)(X, Y).launch(grid=(N // WARP, 1, 1), block=(WARP, 1, 1), stream=stream)


@flyc.jit
def launch_constexpr(X: fx.Tensor, Y: fx.Tensor, policy: fx.Constexpr[int], stream: fx.Stream):
    _body(policy)(X, Y).launch(grid=(N // WARP, 1, 1), block=(WARP, 1, 1), stream=stream)
