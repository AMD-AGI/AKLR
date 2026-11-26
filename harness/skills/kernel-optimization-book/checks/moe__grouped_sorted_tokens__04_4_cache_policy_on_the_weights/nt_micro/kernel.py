"""A streaming microbenchmark of 4-byte buffer loads: each dword of a buffer read once per launch, the loads cached
or non-temporal, and each 128 B line read either whole by one wave's load or split across the 4 waves of a workgroup.

``make(split, cache, mib)`` returns a function of no arguments that launches it once over a buffer of ``mib`` MiB.
  - whole (split=0): lane l of wave w reads dword 64 w + l of the workgroup's 1 KiB: every load of a wave covers two
    whole lines;
  - split (split=1): lane l of wave w reads dword 32 (l // 8) + 8 w + l % 8: a load of a wave touches 8 lines, 32 B
    of each, and the 4 waves together read each line.
Same bytes, same instruction count, same grid: only the lane-to-address map and the cache modifier differ.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr

GRID = 1024


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def _ld(p, offset, cache):
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((1, 268435456), (1, 1)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(cache), fx.Int32)
    fx.copy_atom_call(atom, fx.slice(buf, (None, offset)), reg)
    return fx.Vector(reg.load())[0]


@flyc.kernel
def _stream(SRC: fx.Pointer, OUT: fx.Pointer, SPLIT: fx.Constexpr[int], CACHE: fx.Constexpr[int],
            ITERS: fx.Constexpr[int]):
    t = fx.Int32(fx.gpu.thread_idx.x)
    b = fx.Int32(fx.gpu.block_idx.x)
    w = t // 64
    lane = t % 64
    if const_expr(SPLIT):
        own = (lane // 8) * 32 + w * 8 + lane % 8
    else:
        own = t
    acc = fx.Int32(0)
    for it in range(ITERS):
        acc = acc ^ _ld(SRC, (fx.Int32(it) * GRID + b) * 256 + own, CACHE)
    _p(OUT, fx.Int32)[b * 256 + t] = acc


@functools.cache
def _build(split, cache, iters):
    @flyc.jit
    def dispatch(SRC: fx.Pointer, OUT: fx.Pointer, stream: fx.Stream):
        _stream(SRC, OUT, split, cache, iters).launch(grid=(GRID,), block=(256,), stream=stream)

    null = flyc.from_c_void_p(fx.Uint8, 0, assumed_align=16)
    return flyc.compile(dispatch, null, null, fx.Stream(None))


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr(), assumed_align=16)


def make(split, cache, mib=512, src=None):
    iters = mib * 1024 * 1024 // (GRID * 1024)
    if src is None:
        src = torch.randint(-(2**31), 2**31 - 1, (iters * GRID * 256,), dtype=torch.int32, device="cuda")
    out = torch.empty((GRID * 256,), dtype=torch.int32, device="cuda")
    compiled = _build(int(split), int(cache), iters)

    def run():
        compiled(_ptr(src), _ptr(out), fx.Stream(torch.cuda.current_stream()))
        return out

    run.src, run.out = src, out
    return run


def reference(src):
    """What every variant must write: per workgroup and thread, the xor of the dwords that thread's slot reads in
    the whole map (the split map reads the same 1 KiB per workgroup and iteration, in another lane order, so only
    the xor over all threads of a workgroup is shared): the xor over a workgroup's dwords."""
    iters = src.numel() // (GRID * 256)
    v = src.view(iters, GRID, 256)
    x = v[0].clone()
    for i in range(1, iters):
        x ^= v[i]
    out = x[:, 0].clone()
    for j in range(1, 256):
        out ^= x[:, j]
    return out
