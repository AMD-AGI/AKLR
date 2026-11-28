"""Argument type of a raw torch.Tensor against flyc.from_dlpack. argv: raw|dlpack|dlpack_dyn|nounit"""
import sys, torch
import flydsl.compiler as flyc
import flydsl.expr as fx

@flyc.kernel
def k(A: fx.Tensor, O: fx.Tensor):
    o = fx.logical_divide(O, fx.make_layout(1, 1))
    copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    r = fx.make_rmem_tensor(1, fx.Float32)
    r.store(r.load() * 0.0 + 1.0)
    fx.copy_atom_call(copy, r, fx.slice(o, (None, fx.thread_idx.x)))

@flyc.jit
def f(A: fx.Tensor, O: fx.Tensor, stream: fx.Stream):
    k(A, O).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

mode = sys.argv[1]
a = torch.randn(100, 1000, device="cuda")
o = torch.zeros(64, device="cuda")
if mode == "raw":
    arg = a
elif mode == "dlpack":
    arg = flyc.from_dlpack(a)
elif mode == "dlpack_dyn":
    arg = flyc.from_dlpack(a).mark_shape_dynamic(0, divisibility=4) if True else None
elif mode == "nounit":
    arg = a[:, ::2]
try:
    f(arg, o, torch.cuda.current_stream()); torch.cuda.synchronize()
    print("RESULT ok")
except Exception as e:
    print("RESULT error", type(e).__name__, str(e)[:200].replace("\n", " "))
