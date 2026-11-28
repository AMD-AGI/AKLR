"""LDS: two phases' buffers as two allocations, as one union, a second SharedAllocator. argv: mode"""
import sys, torch
import flydsl.compiler as flyc
import flydsl.expr as fx

mode = sys.argv[1]
NA, NB = 4096, 8192          # phase A: 4096 f32 (16 KiB); phase B: 8192 f32 (32 KiB)

@fx.union
class Phases:
    a: fx.Array[fx.Float32, NA]
    b: fx.Array[fx.Float32, NB]

def _two_leaves(smem):
    return (fx.recast_iter(fx.Float32, smem.allocate(NA * 4, alignment=16).peek().ptr),
            fx.recast_iter(fx.Float32, smem.allocate(NB * 4, alignment=16).peek().ptr))

def _union(smem):
    st = smem.allocate(Phases)
    return fx.recast_iter(fx.Float32, st.a.peek().ptr), fx.recast_iter(fx.Float32, st.b.peek().ptr)

def _two_allocators(smem):
    return (fx.recast_iter(fx.Float32, smem.allocate(NA * 4, alignment=16).peek().ptr),
            fx.recast_iter(fx.Float32, fx.SharedAllocator().allocate(NB * 4, alignment=16).peek().ptr))

ALLOC = {"two_leaves": _two_leaves, "union": _union, "two_allocators": _two_allocators}

@flyc.kernel
def k(O: fx.Tensor):
    tid = fx.thread_idx.x
    smem = fx.SharedAllocator()
    pa, pb = ALLOC[mode](smem)
    x = fx.Float32(tid) + 1.0
    fx.ptr_store(x, fx.add_offset(pa, tid * 16))
    fx.gpu.barrier()
    y = fx.Float32(fx.ptr_load(fx.add_offset(pa, (tid * 16 + 16) % (NA))))
    fx.gpu.barrier()
    fx.ptr_store(y * 2.0, fx.add_offset(pb, tid * 32))
    fx.gpu.barrier()
    z = fx.Float32(fx.ptr_load(fx.add_offset(pb, (tid * 32 + 32) % (NB))))
    o = fx.logical_divide(O, fx.make_layout(1, 1))
    copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    r = fx.make_rmem_tensor(1, fx.Float32)
    r.store(fx.Vector.filled(1, z, fx.Float32) if hasattr(fx.Vector, "filled") else r.load() * 0.0 + z)
    fx.copy_atom_call(copy, r, fx.slice(o, (None, tid)))

@flyc.jit
def f(O: fx.Tensor, stream: fx.Stream):
    k(O).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

o = torch.zeros(256, device="cuda")
try:
    f(o, torch.cuda.current_stream()); torch.cuda.synchronize()
    exp = (((torch.arange(256, device="cuda") + 2) % 256) + 1).float() * 2.0   # z(t) = 2 * x((t + 2) % 256)
    print("RESULT ok correct=%s" % bool(torch.equal(o, exp)), o[:4].tolist(), exp[:4].tolist())
except Exception as e:
    print("RESULT error", type(e).__name__, str(e)[:200].replace("\n", " "))
