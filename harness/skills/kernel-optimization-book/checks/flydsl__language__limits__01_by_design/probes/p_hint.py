"""flyc.compile[{'waves_per_eu': 2}](f, ...) then a plain recompiling f(...): does the second compile carry the hint?
A fresh jit object of the same function is the control. Run with FLYDSL_DUMP_IR=1; prints the kernel dirs in order."""
import sys, torch
import flydsl.compiler as flyc
import flydsl.expr as fx


def make():
    @flyc.kernel
    def k(A: fx.Tensor, O: fx.Tensor):
        a = fx.logical_divide(A, fx.make_layout(1, 1))
        o = fx.logical_divide(O, fx.make_layout(1, 1))
        copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        r = fx.make_rmem_tensor(1, fx.Float32)
        fx.copy_atom_call(copy, fx.slice(a, (None, fx.thread_idx.x)), r)
        r.store(r.load() * 2.0)
        fx.copy_atom_call(copy, r, fx.slice(o, (None, fx.thread_idx.x)))

    @flyc.jit
    def f(A: fx.Tensor, O: fx.Tensor, stream: fx.Stream):
        k(A, O).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return f


stage = sys.argv[1]
s = torch.cuda.current_stream()
a32, o32 = torch.randn(64, device="cuda"), torch.zeros(64, device="cuda")
a16, o16 = torch.randn(64, device="cuda").half(), torch.zeros(64, device="cuda").half()
f = make()
if stage == "compiled":       # 1st compile: through flyc.compile with the hint
    c = flyc.compile[{"waves_per_eu": 2}](f, a32, o32, s); c(a32, o32, s)
elif stage == "after":        # hinted compile, then a plain call on f16 tensors that must recompile
    c = flyc.compile[{"waves_per_eu": 2}](f, a32, o32, s); c(a32, o32, s)
    torch.cuda.synchronize()
    print("HINTS", f.compile_hints)
    import os, glob
    os.environ["FLYDSL_DUMP_DIR"] = os.environ["FLYDSL_DUMP_DIR"] + "_plain"
    f(a16, o16, s)
elif stage == "fresh":        # control: a fresh jit object, plain call on f16
    f(a16, o16, s)
torch.cuda.synchronize()
print("RESULT ok", stage)
