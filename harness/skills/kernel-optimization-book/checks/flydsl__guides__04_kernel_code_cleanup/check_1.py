"""flydsl/guides.md, section "kernel-code-cleanup", line 110 (no evidence ids; unmarked):

  "§3 Raw upstream dialects -> fx.* and Python, scf (replaces "Runtime bounds must be typed (fx.Int64) or the
   rewriter unrolls and drops init="): range(..., init=) is always a runtime scf.for: Python-int bounds become
   index constants. A plain range without init= takes a Python int or fx.Int32 bound (fx.Int64 raises TypeError
   there)."

A compiler fact, not a timing. The check compiles one small FlyDSL kernel per (loop form, bound type) on this
stack (FLYDSL_DUMP_IR into a temp dir, disk cache off), reads the pre-lowering MLIR (00_origin.mlir: scf.for count,
iter_args, arith.constant ... : index bounds) and the final ISA (s_cbranch count: 0 = LLVM unrolled the loop), runs
the kernel on the GPU and reads its output (x = arange(16) fp32, loop sums x[i & 15] over the trip count). Each fact
is a kb.value point: 1.0 = observed, 0.0 = not. Places: init= with Python-int bounds at trips 15, 32, 64, 256;
init= with fx.Int32 runtime and fx.Int64 constant bounds; plain range with Python int, fx.Int32 runtime,
fx.Int64 (start only, stop only, all), fx.Index. No timing: no ruler control.
"""
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__guides__04_kernel_code_cleanup", "page": "flydsl/guides.md", "statements": [110]}

DUMP = tempfile.mkdtemp(prefix="kbcheck_cleanup_loops_")
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = DUMP
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"

import torch  # noqa: E402
import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr.typing import Int32  # noqa: E402
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor  # noqa: E402


def init_python_int(trip):
    @flyc.kernel
    def k_ip(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
        x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
        acc = fx.Float32(0.0)
        for i, state in range(0, trip, 1, init=[acc]):
            nxt = state[0] + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
            result = yield [nxt]
        o[fx.thread_idx.x] = fx.Float32(result)
    return k_ip


@flyc.kernel
def k_init_i32rt(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i, state in range(fx.Int32(0), n, fx.Int32(1), init=[acc]):
        nxt = state[0] + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
        result = yield [nxt]
    o[fx.thread_idx.x] = fx.Float32(result)


@flyc.kernel
def k_init_i64(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i, state in range(fx.Int64(0), fx.Int64(15), fx.Int64(1), init=[acc]):
        nxt = state[0] + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
        result = yield [nxt]
    o[fx.thread_idx.x] = fx.Float32(result)


@flyc.kernel
def k_plain_int(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(0, 15, 1):
        acc = acc + fx.Float32(x[i & fx.Int32(15)])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_plain_i32rt(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        acc = acc + fx.Float32(x[i & fx.Int32(15)])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_plain_i64(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(fx.Int64(0), fx.Int64(15), fx.Int64(1)):
        acc = acc + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_plain_i64stop(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(0, fx.Int64(15), 1):
        acc = acc + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_plain_index(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(fx.Index(0), fx.Index(15), fx.Index(1)):
        acc = acc + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
    o[fx.thread_idx.x] = acc


def _launcher(kernel):
    @flyc.jit
    def launch(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
        kernel(x_ptr, o_ptr, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return launch


def _try(name, kernel, n=15):
    x = torch.arange(16, dtype=torch.float32, device="cuda")
    o = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
    for d in Path(DUMP).iterdir():
        if d.name.startswith(name):
            shutil.rmtree(d)
    err = out = None
    try:
        _launcher(kernel)(x, o, n, torch.cuda.current_stream())
        torch.cuda.synchronize()
        out = float(o[0].item())
    except Exception as e:  # noqa: BLE001 - the error is the reading
        err = f"{type(e).__name__}: {e}"
    origin = isa = ""
    for d in Path(DUMP).iterdir():
        if d.name.startswith(name):
            if (d / "00_origin.mlir").exists():
                origin = (d / "00_origin.mlir").read_text()
            if (d / "22_final_isa.s").exists():
                isa = (d / "22_final_isa.s").read_text()
    print(f"--- {name}: out={out} err={err and err[:300]}")
    return out, err, origin, isa


def _fors(origin):
    return [ln.strip() for ln in origin.splitlines() if "scf.for " in ln]


def _index_bounds(origin):
    """Is the (first) scf.for's upper bound an `arith.constant ... : index`?"""
    consts = set(re.findall(r"(%\S+) = arith\.constant \S+ : index", origin))
    m = re.search(r"scf\.for %\S+ = (%\S+) to (%\S+) step (%\S+)", origin)
    return bool(m) and all(v in consts for v in m.groups())


def _branches(isa):
    return len(re.findall(r"^\s*s_cbranch_\w+", isa, re.M))


def want(trip):
    return float(sum(i & 15 for i in range(trip)))


def run():
    kb.take_gpu()
    points = []
    log = []

    def v(form, what, x, claimed=None, unit="fact", original=False):
        points.append(kb.value({"op": "flydsl_loop_form", "form": form}, [float(x)], what=what, claimed=claimed,
                               unit=unit, line=110, original=original))
        log.append(f"{form} | {what} = {float(x):g}")

    # init= with Python-int bounds: runtime scf.for with index constants and iter_args, at several trip counts
    for trip in (15, 32, 64, 256):
        out, err, origin, isa = _try("k_ip", init_python_int(trip))
        form = f"range(0,{trip},1,init=[acc]) Python-int bounds"
        f = _fors(origin)
        v(form, "scf.for ops in origin MLIR", len(f), claimed=1, unit="ops", original=True)
        v(form, "scf.for carries iter_args (1=yes)", bool(f) and "iter_args" in f[0], claimed=1, original=True)
        v(form, "bounds are arith.constant : index (1=yes)", _index_bounds(origin), claimed=1, original=True)
        v(form, "s_cbranch in final ISA (0 = LLVM unrolled the loop)", _branches(isa), unit="ops")
        v(form, f"output (expect {want(trip):g})", -1 if out is None else out, claimed=want(trip), unit="value")

    for name, kernel, form in (("k_init_i32rt", k_init_i32rt, "range(Int32(0), n:Int32 runtime, Int32(1), init=)"),
                               ("k_init_i64", k_init_i64, "range(Int64(0), Int64(15), Int64(1), init=)")):
        out, err, origin, isa = _try(name, kernel)
        f = _fors(origin)
        v(form, "compiled and ran (1=yes)", err is None, claimed=1)
        v(form, "scf.for ops in origin MLIR", len(f), unit="ops")
        v(form, "output (expect 105)", -1 if out is None else out, claimed=105, unit="value")
        v(form, "s_cbranch in final ISA", _branches(isa), unit="ops")

    for name, kernel, form, ok in (
            ("k_plain_int", k_plain_int, "range(0,15,1) plain, Python int", True),
            ("k_plain_i32rt", k_plain_i32rt, "range(Int32(0), n:Int32 runtime, Int32(1)) plain", True),
            ("k_plain_i64", k_plain_i64, "range(Int64(0), Int64(15), Int64(1)) plain", False),
            ("k_plain_i64stop", k_plain_i64stop, "range(0, Int64(15), 1) plain (Int64 stop only)", False),
            ("k_plain_index", k_plain_index, "range(Index(0), Index(15), Index(1)) plain", None)):
        out, err, origin, isa = _try(name, kernel)
        v(form, "compiled and ran (1=yes)", err is None, claimed=None if ok is None else (1 if ok else None),
          original=ok is not None)
        v(form, "raised TypeError (1=yes)", (err or "").startswith("TypeError"), claimed=None if ok is not False else 1,
          original=ok is not None)
        if err:
            log.append(f"{form} | error: {err[:200]}")
        if out is not None:
            v(form, "output (expect 105)", out, claimed=105, unit="value")
            v(form, "scf.for ops in origin MLIR", len(_fors(origin)), unit="ops")
            v(form, "s_cbranch in final ISA", _branches(isa), unit="ops")
    return {"points": points, "finding": "; ".join(log)}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"], indent=1))
