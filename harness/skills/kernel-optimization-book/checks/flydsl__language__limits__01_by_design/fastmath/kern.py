"""An elementwise f32x4 kernel doing R rounds of hot math per element, in fast-math variants:
  exp2_default  x = exp2(x) * 0.5 - 0.5          (fx.exp2 with no fastmath: range-reduction code around v_exp_f32)
  exp2_fast     same, fx.exp2(x, fastmath="fast")
  fma_default   x = x * 0.999 + 0.001             (v_pk_mul_f32 + v_pk_add_f32)
  fma_contract  same inside `with fx.fastmath("contract")`  (v_pk_fma_f32)
One thread per f32x4, 256 threads a workgroup."""
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx

BLOCK = 256


def _round(mode):
    if mode == "exp2_default":
        return lambda x: fx.exp2(x) * 0.5 - 0.5
    if mode == "exp2_fast":
        return lambda x: fx.exp2(x, fastmath="fast") * 0.5 - 0.5
    return lambda x: x * 0.999 + 0.001


def build(mode, R):
    step = _round(mode)
    contract = mode == "fma_contract"

    def body(x):
        for _ in fx.range_constexpr(R):
            x = step(x)
        return x

    @flyc.kernel
    def k(A: fx.Tensor, O: fx.Tensor):
        t = fx.block_idx.x * BLOCK + fx.thread_idx.x
        a = fx.logical_divide(A, fx.make_layout(4, 1))
        o = fx.logical_divide(O, fx.make_layout(4, 1))
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        r = fx.make_rmem_tensor(4, fx.Float32)
        fx.copy_atom_call(copy, fx.slice(a, (None, t)), r)
        if contract:
            with fx.fastmath("contract"):
                r.store(body(r.load()))
        else:
            r.store(body(r.load()))
        fx.copy_atom_call(copy, r, fx.slice(o, (None, t)))

    @flyc.jit
    def f(A: fx.Tensor, O: fx.Tensor, nblk: fx.Int32, stream: fx.Stream):
        k(A, O).launch(grid=(nblk, 1, 1), block=(BLOCK, 1, 1), stream=stream)
    return f


def reference(a, mode, R):
    x = a.double()
    for _ in range(R):
        x = torch.exp2(x) * 0.5 - 0.5 if mode.startswith("exp2") else x * 0.999 + 0.001
    return x
