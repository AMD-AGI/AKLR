"""One case of the buffer_load offset-units check, in its own process (a memory fault ends it).

usage: probe.py <size_bytes> <desc: max|nrec> <units: bytes|dwords> [<placement: alone|neighbor>]
"alone": the buffer is its own allocation. "neighbor": it is the first size bytes of one allocation of 4*size+16
bytes whose rest holds 0x5A5A5A5A, so every byte a 4x-off offset can reach is mapped and known.
Each thread t owns bytes [16t, 16t+16) of a uint8 buffer of size_bytes whose dword i holds i+1 (never 0).
It passes either the byte offset 16t ("bytes", the mistake) or 16t//4 ("dwords") as the offset of
buffer_load(rsrc, off, vec_width=4, dtype=T.i32), and stores the 4 dwords it got. Prints one RESULT line.
"""
import sys
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import ptrtoint
from flydsl.expr.typing import T
from aiter.ops.flydsl.kernels import buffer_ops

size, desc, units = int(sys.argv[1]), sys.argv[2], sys.argv[3]
placement = sys.argv[4] if len(sys.argv) > 4 else "alone"
BLOCK = 256
threads = size // 16
nrec = size if desc == "nrec" else None
shift = 0 if units == "bytes" else 2


@flyc.kernel
def probe_kernel(src: fx.Tensor, out: fx.Tensor):
    t = fx.block_idx.x * BLOCK + fx.thread_idx.x
    byte_off = fx.Int32(t) * fx.Int32(16)
    off = byte_off >> fx.Int32(shift) if shift else byte_off
    src_rsrc = buffer_ops.create_buffer_resource(src, max_size=True, num_records_bytes=nrec)
    out_rsrc = buffer_ops.create_buffer_resource(out, max_size=True, num_records_bytes=size)
    v = buffer_ops.buffer_load(src_rsrc, off, vec_width=4, dtype=T.i32)
    buffer_ops.buffer_store(v, out_rsrc, fx.Int32(t) * fx.Int32(4))


@flyc.jit
def launch(src: fx.Tensor, out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    probe_kernel(src, out).launch(grid=(threads // BLOCK, 1, 1), block=(BLOCK, 1, 1), stream=stream)


if placement == "neighbor":
    whole = torch.full((size + 4,), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
    whole[: size // 4] = torch.arange(size // 4, dtype=torch.int32, device="cuda") + 1
    src = whole.view(torch.uint8)[:size]
else:
    src = (torch.arange(size // 4, dtype=torch.int32, device="cuda") + 1).view(torch.uint8)
out = torch.full((size // 4,), -7, dtype=torch.int32, device="cuda")
launch(src.view(torch.float8_e4m3fn), out.view(torch.uint8))
torch.cuda.synchronize()
got = out.view(threads, 4).cpu().long()
t = torch.arange(threads).long()
# the byte address the load starts at: the offset times 4 in 32 bits (the voffset register wraps at 4 GiB)
first = (t * 16 // 4) if units == "dwords" else ((t * 64) % 2**32) // 4
want = first[:, None] + torch.arange(4)[None, :] + 1                    # the value there, if inside
inside = (first[:, None] + torch.arange(4)[None, :]) < size // 4
match = ((got == want) & inside).all(1)
zero = (got == 0).all(1)
lanes_inside = inside.all(1)
other = ~(match | zero)
neighbor = (got == 0x5A5A5A5A).all(1) & ~lanes_inside
wrapped = lanes_inside & ((t * (64 if units == "bytes" else 16)) >= 2**32)
print(f"RESULT threads={threads} inside={int(lanes_inside.sum())} wrapped_inside={int(wrapped.sum())} match={int(match.sum())} "
      f"zero={int(zero.sum())} other={int(other.sum())} past_end_zero={int((zero & ~lanes_inside).sum())} "
      f"past_end_other={int((other & ~lanes_inside).sum())} past_end_neighbor={int(neighbor.sum())}", flush=True)
