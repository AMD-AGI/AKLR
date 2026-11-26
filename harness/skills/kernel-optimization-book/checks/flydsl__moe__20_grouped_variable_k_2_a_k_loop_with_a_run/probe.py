"""Probe kernels for flydsl/moe.md:280: one runtime ``range(n)`` per loop-body form, traced and run.

``probe(form)`` builds a tiny @flyc.kernel whose body is a runtime loop of n=5 steps, records the names the
rewriter passes to ``scf_for_dispatch`` as carried state, runs it and returns
{"carried": [...], "error": "<type: message>" or None, "out": float or None} (out should be 5.0 when it ran)."""
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler import ast_rewriter as ar
from flydsl.expr import arith, rocdl
from flydsl.expr.typing import as_ir_value
from flydsl.expr.typing import T

SEEN = []
_orig = ar.ASTRewriter.rewrite_globals["scf_for_dispatch"]


def _spy(start, stop, step, body_fn, *, result_names=(), **kw):
    SEEN.append(tuple(result_names))
    return _orig(start, stop, step, body_fn, result_names=result_names, **kw)


ar.ASTRewriter.rewrite_globals["scf_for_dispatch"] = _spy


class Loader:
    """A helper object of the kind the page names: plain Python, holds a DSL value, not flattenable."""

    def __init__(self):
        self.count = fx.Float32(0.0)

    def step(self):
        self.count = self.count + fx.Float32(1.0)


def bump(holder):
    return None


def _store(C, v):
    Cb = fx.rocdl.make_buffer_tensor(C)
    r = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
    zero = arith.constant(0, type=T.i32)
    # every lane writes the same value to element 0 (a helper's `if` is not rewritten)
    rocdl.raw_ptr_buffer_store(as_ir_value(fx.Float32(v)), as_ir_value(r), zero, zero)


def build(form):
    if form == "scalar_rebind":            # x = x + 1: carried
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            x = fx.Float32(0.0)
            for i in range(n):
                x = x + fx.Float32(1.0)
            _store(C, x)
    elif form == "list_subscript":         # acc[i] = ...: carried as a list
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            acc = [fx.Float32(0.0), fx.Float32(0.0)]
            for i in range(n):
                acc[0] = acc[0] + fx.Float32(1.0)
            _store(C, acc[0])
    elif form == "namespace_rebind":       # SimpleNamespace carried
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            st = types.SimpleNamespace(a=fx.Float32(0.0), b=fx.Float32(0.0))
            for i in range(n):
                st = types.SimpleNamespace(a=st.a + fx.Float32(1.0), b=st.b)
            _store(C, st.a)
    elif form == "python_int":             # bare Python scalar carried (page: must be a DSL value)
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            x = 0
            for i in range(n):
                x = x + 1
            _store(C, fx.Float32(x) if not isinstance(x, int) else fx.Float32(float(x)))
    elif form == "helper_method":          # method call on a helper object: carried, cannot flatten
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            ld = Loader()
            for i in range(n):
                ld.step()
            _store(C, ld.count)
    elif form == "helper_passed":          # helper only passed to a plain function: not carried
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            ld = Loader()
            x = fx.Float32(0.0)
            for i in range(n):
                bump(ld)
                x = x + fx.Float32(1.0)
            _store(C, x)
    elif form == "rmem_passed":            # rmem tensor only passed to a function: not carried
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            acc = fx.make_rmem_tensor(4, fx.Float32)
            x = fx.Float32(0.0)
            for i in range(n):
                bump(acc)
                x = x + fx.Float32(1.0)
            _store(C, x)
    elif form == "rmem_subscript":         # acc[i] = ... on an rmem tensor: carried
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            acc = fx.make_rmem_tensor(4, fx.Float32)
            acc[0] = fx.Float32(0.0)
            for i in range(n):
                acc[0] = acc[0] + fx.Float32(1.0)
            _store(C, acc[0])
    elif form == "body_local":             # y first bound inside the body: not carried (only pre-loop names are)
        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(C: fx.Tensor, n: fx.Int32):
            x = fx.Float32(0.0)
            for i in range(n):
                y = fx.Float32(1.0)
                x = x + y
            _store(C, x)
    else:
        raise ValueError(form)

    @flyc.jit
    def launch(C: fx.Tensor, n: fx.Int32, stream: fx.Stream):
        k(C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


FORMS = ["scalar_rebind", "list_subscript", "namespace_rebind", "python_int", "helper_method", "helper_passed",
         "rmem_passed", "rmem_subscript", "body_local"]


def probe(form, n=5):
    SEEN.clear()
    out = torch.zeros(4, dtype=torch.float32, device="cuda")
    error = None
    try:
        build(form)(out, n, torch.cuda.current_stream())
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001 - the probe reports what failed
        error = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
    return {"carried": [list(s) for s in SEEN], "error": error,
            "out": None if error else float(out[0].item())}


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:] or FORMS:
        print(f, probe(f))
