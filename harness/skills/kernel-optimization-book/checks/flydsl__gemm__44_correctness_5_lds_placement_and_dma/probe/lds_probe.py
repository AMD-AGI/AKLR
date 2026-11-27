"""LDS probe: a FlyDSL kernel that writes the LDS byte address of each field of an @fx.struct, allocated by
SharedAllocator(static=True or False), to global memory. Fields are Int32 arrays; their sizes in bytes and the
declaration order are given per layout below."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import Int32
from flydsl.expr.typing import Vector as Vec


def _struct(name, fields):
    """An @fx.struct class with Int32 array fields (name, bytes) in the given declaration order."""
    ann = {f: fx.Array[Int32, nbytes // 4, 16] for f, nbytes in fields}
    cls = type(name, (), {"__annotations__": ann, "__qualname__": name, "__module__": __name__})
    return fx.struct(cls)


def offsets(fields, static=True):
    """{field: LDS byte address} read back from the GPU for the struct of `fields` (list of (name, bytes))."""
    S = _struct("P_" + "_".join(f for f, _ in fields) + ("_s" if static else "_d"), fields)
    names = [f for f, _ in fields]

    @flyc.kernel
    def probe(out_t):
        lds = fx.SharedAllocator(static=static).allocate(S).peek()
        base = fx.get_iter(out_t)
        for k, f in enumerate(names):
            addr = fx.ptrtoint(getattr(lds, f).ptr)
            fx.ptr_store(Vec.from_elements([fx.Int32(addr)], Int32), fx.add_offset(base, k))
            # touch the field so it is a live LDS buffer
            fx.ptr_store(Vec.from_elements([fx.Int32(k)], Int32), getattr(lds, f).ptr)

    @flyc.jit
    def launch(out_t, stream: fx.Stream):
        probe(out_t).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    out = torch.full((len(names),), -1, dtype=torch.int32, device="cuda")
    launch(out, fx.Stream(torch.cuda.current_stream()))
    torch.cuda.synchronize()
    return dict(zip(names, out.tolist()))


if __name__ == "__main__":
    print(offsets([("x", 4096), ("y", 4096)]))
    print(offsets([("y", 4096), ("x", 4096)]))
    print(offsets([("a", 4096), ("b", 16384), ("c", 8192)]))
    print(offsets([("a", 4096), ("b", 16384), ("c", 8192)], static=False))
