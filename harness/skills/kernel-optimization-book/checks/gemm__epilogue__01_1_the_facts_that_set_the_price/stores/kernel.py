"""Store microbenchmark: every wave issues Q buffer stores of W bytes per lane; in one instruction the 64 lanes form
64 / L runs of L lanes, a run writing L * W contiguous bytes of one row of a matrix of pitch P bytes. Instruction i
writes column block i % NCB (block j starts at byte j * CB of its rows) of row group i // NCB, shifted OFF bytes. Total bytes written are
NINSTR * 64 * W whatever the pattern, so arms of equal W * NINSTR write the same bytes. Nothing else runs."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import T

THREADS = 256
WAVES = 4


def _rsrc(tensor, nbytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=nbytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _data(W):
    if W == 2:
        return arith.constant(1.0, type=T.bf16)
    return {4: arith.constant(1.0, type=T.f32), 8: arith.constant_vector(1.0, T.f32x2),
            16: arith.constant_vector(1.0, T.f32x4)}[W]


def geometry(W, L, CB, P, total_bytes, OFF=0):
    ninstr = total_bytes // (64 * W)
    ncb = (P - OFF - L * W) // CB + 1
    rows_per = 64 // L
    groups = (ninstr + ncb - 1) // ncb
    return ninstr, ncb, groups * rows_per * P


@functools.cache
def compiled(W, L, CB, P, total_bytes, grid=1024, OFF=0, aux=0):
    ninstr, ncb, nbytes = geometry(W, L, CB, P, total_bytes, OFF)
    nwaves = grid * WAVES
    assert ninstr % nwaves == 0
    Q = ninstr // nwaves
    rows_per = 64 // L

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def store_bench(C: fx.Tensor):
        rsrc = _rsrc(C, nbytes)
        tid = fx.thread_idx.x
        lane = tid % 64
        gw = fx.block_idx.x * WAVES + tid // 64
        v = _data(W)
        lane_off = (lane // L) * P + (lane % L) * W + OFF
        for q in range_constexpr(Q):
            i = gw + q * nwaves
            off = (i // ncb) * (rows_per * P) + (i % ncb) * CB + lane_off
            rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(v), rsrc, fx.arith.unwrap(off), fx.arith.unwrap(fx.arith.constant(0)),
                                        aux=ir.IntegerAttr.get(T.i32, aux))

    @flyc.jit
    def launch(C: fx.Tensor, stream: fx.Stream):
        store_bench(C).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    c = torch.empty((nbytes // 2,), dtype=torch.bfloat16, device="cuda")
    fn = flyc.compile(launch, c, fx.Stream(torch.cuda.current_stream()))
    return fn, nbytes


def make(W, L, CB, P, total_bytes, grid=1024, OFF=0):
    """A call of no arguments that runs the pattern once on its own buffer (OFF: every block shifted OFF bytes)."""
    fn, nbytes = compiled(W, L, CB, P, total_bytes, grid, OFF)
    c = torch.empty((nbytes // 2,), dtype=torch.bfloat16, device="cuda")
    return lambda: fn(c, fx.Stream(torch.cuda.current_stream())), c
