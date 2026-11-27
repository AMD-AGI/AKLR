"""Minimal FlyDSL probes of how the high bf16 of a packed pair reaches memory.

Each lane converts an fp32 pair (x[2i], x[2i+1]) to bf16 with one packed convert and stores the two halves to
rows N apart (out[i] and out[N + i]), so the two 16-bit stores cannot merge into one 32-bit store.
VARIANT picks how the store is written:
  0 buffer_copy16  - fx.copy with rocdl.BufferCopy16b of each element of the bf16 fragment
  1 raw_buffer     - rocdl.raw_ptr_buffer_store of each bf16 element
  2 global_copy16  - fx.copy with UniversalCopy16b into a plain global view (no buffer descriptor)
"""

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def _probe(X: fx.Tensor, O: fx.Tensor, N: fx.Constexpr[int], VARIANT: fx.Constexpr[int]):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    if fx.const_expr(VARIANT == 2):
        x = fx.make_view(fx.get_iter(X), fx.make_layout((2 * N,), (1,)))
        o = fx.make_view(fx.get_iter(O), fx.make_layout((2 * N,), (1,)))
    else:
        xb = fx.rocdl.make_buffer_tensor(X, num_records_bytes=2 * N * 4)
        ob = fx.rocdl.make_buffer_tensor(O, num_records_bytes=2 * N * 2)
        x = fx.make_view(fx.get_iter(xb), fx.make_layout((2 * N,), (1,)))
        o = fx.make_view(fx.get_iter(ob), fx.make_layout((2 * N,), (1,)))
    xp = fx.flat_divide(x, (2,))
    pair = fx.make_fragment_like(xp[None, 0])
    if fx.const_expr(VARIANT == 2):
        fx.copy(fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32), xp[None, i], pair)
    else:
        fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Float32), xp[None, i], pair)
    result = fx.make_fragment_like(pair, fx.BFloat16)
    result.store(pair.load().to(fx.BFloat16))
    oc = fx.flat_divide(o, (1,))
    rc = fx.flat_divide(result, (1,))
    if fx.const_expr(VARIANT == 0):
        st = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        fx.copy(st, rc[None, 0], oc[None, i])
        fx.copy(st, rc[None, 1], oc[None, N + i])
    elif fx.const_expr(VARIANT == 1):
        rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(o))
        for h in fx.range_constexpr(2):
            off = (h * N + i) * 2
            fx.rocdl.raw_ptr_buffer_store(result[h].ir_value(), rsrc, off.ir_value(), fx.Int32(0).ir_value())
    else:
        st = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
        fx.copy(st, rc[None, 0], oc[None, i])
        fx.copy(st, rc[None, 1], oc[None, N + i])


@flyc.jit
def _launch(X: fx.Tensor, O: fx.Tensor, N: fx.Constexpr[int], VARIANT: fx.Constexpr[int], stream: fx.Stream):
    _probe(X, O, N, VARIANT).launch(grid=(N // 256,), block=(256,), stream=stream)


def run(x: torch.Tensor, variant: int) -> torch.Tensor:
    """x: fp32 of 2*N; returns bf16 of 2*N: out[:N] = bf16(x[0::2]), out[N:] = bf16(x[1::2])."""
    n = x.numel() // 2
    out = torch.empty(2 * n, dtype=torch.bfloat16, device=x.device)
    _launch(x, out, n, variant, torch.cuda.current_stream())
    return out
