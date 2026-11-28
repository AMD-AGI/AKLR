"""A VALU-only kernel that keeps NV f32x4 values live through ROUNDS rounds of FMA-free mul+add chains, built
in variants of register-file handling at waves_per_eu 4:
  plain      waves_per_eu 4 only
  mark       waves_per_eu 4 + an empty rocdl.asyncmark() / wait_asyncmark(0) at entry
  mark_agpr0 as mark, plus llvm.passthrough amdgpu-agpr-alloc 0
  agpr0      waves_per_eu 4 + amdgpu-agpr-alloc 0
Each variant is its own @flyc.jit object (compile hints stick to the jit object)."""
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx

BLOCK = 256


def build(variant, NV=28, ROUNDS=48, waves_per_eu=4):
    attrs = {}
    if variant in ("mark_agpr0", "agpr0"):
        attrs = {"llvm.passthrough": [["amdgpu-agpr-alloc", "0"]]}
    use_mark = variant in ("mark", "mark_agpr0")

    @flyc.kernel
    def k(A: fx.Tensor, O: fx.Tensor):
        if fx.const_expr(use_mark) if hasattr(fx, "const_expr") else use_mark:
            fx.rocdl.asyncmark()
            fx.rocdl.wait_asyncmark(0)
        t = fx.block_idx.x * BLOCK + fx.thread_idx.x
        a = fx.logical_divide(A, fx.make_layout(4, 1))
        o = fx.logical_divide(O, fx.make_layout(4, 1))
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        vals = []
        for j in fx.range_constexpr(NV):
            r = fx.make_rmem_tensor(4, fx.Float32)
            fx.copy_atom_call(copy, fx.slice(a, (None, t * NV + j)), r)
            vals.append(r.load())
        for _ in fx.range_constexpr(ROUNDS):
            vals = [vals[j] * 0.5 + vals[(j + 1) % NV] * vals[(j + 5) % NV] * 0.25 for j in range(NV)]
        acc = vals[0]
        for j in fx.range_constexpr(1, NV):
            acc = acc + vals[j]
        out = fx.make_rmem_tensor(4, fx.Float32)
        out.store(acc)
        fx.copy_atom_call(copy, out, fx.slice(o, (None, t)))

    def launch_fn(A: fx.Tensor, O: fx.Tensor, nblk: fx.Int32, stream: fx.Stream):
        k(A, O, value_attrs=attrs).launch(grid=(nblk, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    jf = flyc.jit(launch_fn)
    jf.compile_hints = {**jf.compile_hints, "waves_per_eu": waves_per_eu}
    return jf


def inputs(nblk, NV=28):
    g = torch.Generator(device="cuda").manual_seed(0)
    # values near 1 keep the chains finite
    a = 1.0 + 0.001 * torch.randn(nblk * BLOCK * NV * 4, device="cuda", generator=g)
    o = torch.empty(nblk * BLOCK * 4, device="cuda")
    return a, o
