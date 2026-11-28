import os, sys, torch
import flydsl.compiler as flyc
import flydsl.expr as fx

def make(mode):
    @flyc.kernel
    def k(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        i = fx.block_idx.x * 64 + fx.thread_idx.x
        a = fx.logical_divide(A, fx.make_layout(4, 1))
        b = fx.logical_divide(B, fx.make_layout(4, 1))
        c = fx.logical_divide(C, fx.make_layout(4, 1))
        d = fx.logical_divide(D, fx.make_layout(4, 1))
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        ra = fx.make_rmem_tensor(4, fx.Float32); rb = fx.make_rmem_tensor(4, fx.Float32)
        rc = fx.make_rmem_tensor(4, fx.Float32); rd = fx.make_rmem_tensor(4, fx.Float32)
        fx.copy_atom_call(copy, fx.slice(a, (None, i)), ra)
        fx.copy_atom_call(copy, fx.slice(b, (None, i)), rb)
        fx.copy_atom_call(copy, fx.slice(c, (None, i)), rc)
        if mode == "fma_default":
            rd.store(ra.load() * rb.load() + rc.load())
        elif mode == "fma_contract":
            with fx.fastmath("contract"):
                rd.store(ra.load() * rb.load() + rc.load())
        elif mode == "exp2_default":
            rd.store(fx.exp2(ra.load()))
        elif mode == "exp2_fast":
            rd.store(fx.exp2(ra.load(), fastmath="fast"))
        elif mode == "exp_fast":
            rd.store(fx.exp(ra.load(), fastmath="fast"))
        fx.copy_atom_call(copy, rd, fx.slice(d, (None, i)))

    @flyc.jit
    def f(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, D: fx.Tensor, stream: fx.Stream):
        k(A, B, C, D).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return f

if __name__ == "__main__":
    mode = sys.argv[1]
    t = [torch.randn(256, device="cuda") for _ in range(4)]
    make(mode)(*t, torch.cuda.current_stream()); torch.cuda.synchronize()
    print("ok", mode)
