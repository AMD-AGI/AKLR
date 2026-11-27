"""flydsl/debug-flydsl-kernel.md, section "The three loop forms" (no evidence ids; all three statements unmarked).

  257: "Only `range_constexpr` unrolls. Both `range` forms become a runtime `scf.for`, so the induction variable
        is an SSA value and cannot index a Python list"
  273: "`range(a, b, s)` | `scf.for` on `i32` | inferred: every name bound before the loop and reassigned in the body
        becomes an `iter_arg`, so `data = next_data` is carried | Python `int` or `fx.Int32`; `fx.Int64` raises
        `TypeError: for-loop start must be i32, got i64`"
        (and the row below it: `range(a, b, s, init=[...])` -> `scf.for` on `index`, only what you `yield` is
        carried, Python int / fx.Int32 / fx.Int64 bounds are fine)
  276: "Python-int bounds do not unroll a `range(..., init=...)` loop or drop `init=` ... a plain `range` does carry
        a rebound name as an `iter_arg`. A name that is `None` before a runtime loop, `if`/`else` or `while` and
        assigned inside it raises `TypeError`"

These are compiler facts, not timings. The check compiles one small FlyDSL kernel per loop form on this stack
(FLYDSL_DUMP_IR into a temp dir, cache off), reads the pre-lowering MLIR (00_origin) and the final ISA, runs the
kernel on the GPU and reads its output (x = arange(16) fp32, so sum x[0:15] = 105, sum x[0:4] = 6). Each fact is a
kb.value point: 1.0 = the statement's fact was observed, 0.0 = it was not; outputs are points of their own.
No timing is taken: no statement here is about time, so there is no ruler control.
"""
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__debug-flydsl-kernel__19_the_three_loop_forms", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [257, 273, 276]}

DUMP = tempfile.mkdtemp(prefix="kbcheck_loops_")
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = DUMP
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"

import torch  # noqa: E402
import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr.typing import Int32  # noqa: E402
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor  # noqa: E402


# ---- one kernel per loop form; every kernel writes o[tid] -------------------------------------------------------

@flyc.kernel
def k_constexpr_list(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    vals = [fx.Float32(x[0]), fx.Float32(x[1]), fx.Float32(x[2]), fx.Float32(x[3])]
    acc = fx.Float32(0.0)
    for i in range_constexpr(4):  # noqa: F821 - provided by the rewriter
        acc = acc + vals[i]
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_range_list(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    vals = [fx.Float32(x[0]), fx.Float32(x[1]), fx.Float32(x[2]), fx.Float32(x[3])]
    acc = fx.Float32(0.0)
    for i in range(4):
        acc = acc + vals[i]
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_auto_carry(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(0, 15, 1):
        acc = acc + fx.Float32(x[i])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_auto_runtime_i32(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        acc = acc + fx.Float32(x[i])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_auto_i64(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i in range(fx.Int64(0), fx.Int64(15), fx.Int64(1)):
        acc = acc + fx.Float32(x[fx.Int32(i)])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_init_yield(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i, state in range(0, 15, 1, init=[acc]):
        nxt = state[0] + fx.Float32(x[fx.Int32(i)])
        result = yield [nxt]
    o[fx.thread_idx.x] = fx.Float32(result)


@flyc.kernel
def k_init_i64(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    for i, state in range(fx.Int64(0), fx.Int64(15), fx.Int64(1), init=[acc]):
        nxt = state[0] + fx.Float32(x[fx.Int32(i)])
        result = yield [nxt]
    o[fx.thread_idx.x] = fx.Float32(result)


@flyc.kernel
def k_init_rebind(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    # `other` is rebound in the body but not yielded: the statement says it is not carried
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = fx.Float32(0.0)
    other = fx.Float32(1000.0)
    for i, state in range(0, 15, 1, init=[acc]):
        other = other + fx.Float32(x[fx.Int32(i)])
        nxt = state[0] + fx.Float32(x[fx.Int32(i)])
        result = yield [nxt]
    o[fx.thread_idx.x] = other


@flyc.kernel
def k_none_for(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = None
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        acc = fx.Float32(x[i])
    o[fx.thread_idx.x] = acc


@flyc.kernel
def k_none_if(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    v = None
    if n > fx.Int32(3):
        v = fx.Float32(x[1])
    else:
        v = fx.Float32(x[2])
    o[fx.thread_idx.x] = v


@flyc.kernel
def k_none_while(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
    i = fx.Int32(0)
    v = None
    while i < n:
        v = fx.Float32(x[i])
        i = i + fx.Int32(1)
    o[fx.thread_idx.x] = v


def make_const_trip(trip, with_init):
    """A loop of `trip` iterations with Python-int bounds: does LLVM unroll it in the final ISA?"""
    if with_init:
        @flyc.kernel
        def k_trip(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
            x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
            acc = fx.Float32(0.0)
            for i, state in range(0, trip, 1, init=[acc]):
                nxt = state[0] + fx.Float32(x[fx.Int32(i) & fx.Int32(15)])
                result = yield [nxt]
            o[fx.thread_idx.x] = fx.Float32(result)
    else:
        @flyc.kernel
        def k_trip(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
            x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
            acc = fx.Float32(0.0)
            for i in range(0, trip, 1):
                acc = acc + fx.Float32(x[i & fx.Int32(15)])
            o[fx.thread_idx.x] = acc
    return k_trip


TRIPS = (16, 32, 64, 256, 1024)


def _launcher(kernel):
    @flyc.jit
    def launch(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
        kernel(x_ptr, o_ptr, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return launch


def _try(name, kernel, n=15):
    """Compile and run one kernel: (output or None, error text or None, origin MLIR, final ISA)."""
    x = torch.arange(16, dtype=torch.float32, device="cuda")
    o = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
    import shutil
    for d in Path(DUMP).iterdir():  # a kernel of the same name reuses its dump folder
        if d.name.startswith(name):
            shutil.rmtree(d)
    before = set(Path(DUMP).iterdir())
    err, out = None, None
    try:
        _launcher(kernel)(x, o, n, torch.cuda.current_stream())
        torch.cuda.synchronize()
        out = float(o[0].item())
    except Exception as e:  # noqa: BLE001 - the error is the reading
        err = f"{type(e).__name__}: {e}"
    new = [p for p in Path(DUMP).iterdir() if p not in before and p.name.startswith(name)]
    origin = isa = ""
    for d in new:
        if (d / "00_origin.mlir").exists():
            origin = (d / "00_origin.mlir").read_text()
        if (d / "22_final_isa.s").exists():
            isa = (d / "22_final_isa.s").read_text()
    print(f"--- {name}: out={out} err={err and err[:300]}")
    return out, err, origin, isa


def _fors(origin):
    """The scf.for ops of the origin MLIR: (iv type, has iter_args)."""
    found = []
    for line in origin.splitlines():
        if "scf.for " in line:
            m = re.search(r"scf\.for (%\S+) = \S+ to \S+ step \S+(.*?)(?::\s*(\S+))?\s*\{", line)
            iv_type = "index"
            if m and m.group(3):
                iv_type = m.group(3)
            found.append((iv_type, "iter_args" in line, line.strip()[:200]))
    return found


def _branches(isa):
    return len(re.findall(r"^\s*s_cbranch_\w+", isa, re.M))


def run():
    kb.take_gpu()
    points = []
    readings = {}
    for name, kernel in (("k_constexpr_list", k_constexpr_list), ("k_range_list", k_range_list),
                         ("k_auto_carry", k_auto_carry), ("k_auto_runtime_i32", k_auto_runtime_i32),
                         ("k_auto_i64", k_auto_i64), ("k_init_yield", k_init_yield), ("k_init_i64", k_init_i64),
                         ("k_init_rebind", k_init_rebind), ("k_none_for", k_none_for), ("k_none_if", k_none_if),
                         ("k_none_while", k_none_while)):
        readings[name] = _try(name, kernel)
        out, err, origin, isa = readings[name]
        fors = _fors(origin)
        for f in fors:
            print("    ", f[2])
        print(f"     scf.for={len(fors)} isa s_cbranch={_branches(isa)}")

    for trip in TRIPS:
        for with_init in (False, True):
            readings[f"trip{trip}_{with_init}"] = _try("k_trip", make_const_trip(trip, with_init))
            print(f"     trip={trip} init={with_init} s_cbranch={_branches(readings[f'trip{trip}_{with_init}'][3])}")

    def v(line, form, what, x, claimed=None, unit="fact"):
        points.append(kb.value({"op": "flydsl_loop_form", "form": form}, [float(x)], what=what, claimed=claimed,
                               unit=unit, line=line, original=True))

    def fors(name):
        return _fors(readings[name][2])

    # 257: range_constexpr unrolls (no scf.for), range does not; a runtime iv cannot index a Python list
    out, err, _, isa = readings["k_constexpr_list"]
    v(257, "range_constexpr(4), Python-list index", "scf.for ops in origin MLIR", len(fors("k_constexpr_list")),
      unit="ops")
    v(257, "range_constexpr(4), Python-list index", "output (expect 6)", -1 if out is None else out, claimed=6,
      unit="value")
    out, err, _, _ = readings["k_range_list"]
    v(257, "range(4), Python-list index", "raised at trace time (1=yes)", err is not None)
    v(257, "range(4) with Python-int bounds", "scf.for ops in origin MLIR", len(fors("k_auto_carry")), claimed=1,
      unit="ops")
    v(257, "range(0,15,1,init=[acc]) with Python-int bounds", "scf.for ops in origin MLIR",
      len(fors("k_init_yield")), claimed=1, unit="ops")
    v(257, "range(0,15,1) plain, final ISA", "s_cbranch in final ISA (loop kept after LLVM)",
      _branches(readings["k_auto_carry"][3]), unit="ops")
    v(257, "range(0,15,1,init=) final ISA", "s_cbranch in final ISA (loop kept after LLVM)",
      _branches(readings["k_init_yield"][3]), unit="ops")
    v(257, "range_constexpr(4) final ISA", "s_cbranch in final ISA", _branches(isa), unit="ops")

    v(257, "range(Int32(0), n:Int32 runtime, Int32(1)) final ISA", "s_cbranch in final ISA (loop kept after LLVM)",
      _branches(readings["k_auto_runtime_i32"][3]), unit="ops")
    for trip in TRIPS:
        for with_init in (False, True):
            out, err, _, isa = readings[f"trip{trip}_{with_init}"]
            form = f"range(0,{trip},1{',init=[acc]' if with_init else ''}) Python-int bounds"
            v(257, form, "s_cbranch in final ISA (0 = LLVM unrolled it fully)", _branches(isa), unit="ops")
            want = 120.0 * trip / 16
            v(257, form, f"output (expect {want:g})", -1 if out is None else out, claimed=want, unit="value")

    # 273: plain range: scf.for on i32, rebound name carried as iter_arg; Int32 bounds ok; Int64 raises
    f = fors("k_auto_carry")
    v(273, "range(0,15,1) plain", "iv is i32 (1=yes)", bool(f) and f[0][0] == "i32")
    v(273, "range(0,15,1) plain", "rebound name is an iter_arg (1=yes)", bool(f) and f[0][1])
    out = readings["k_auto_carry"][0]
    v(273, "range(0,15,1) plain", "output (expect 105)", -1 if out is None else out, claimed=105, unit="value")
    out = readings["k_auto_runtime_i32"][0]
    v(273, "range(Int32(0), n:Int32, Int32(1)) plain, n=15", "output (expect 105)", -1 if out is None else out,
      claimed=105, unit="value")
    err = readings["k_auto_i64"][1] or ""
    v(273, "range(Int64...) plain", "raises 'TypeError: for-loop start must be i32, got i64' (1=yes)",
      err.startswith("TypeError") and "for-loop start must be i32, got i64" in err)
    # the init= row
    f = fors("k_init_yield")
    v(273, "range(0,15,1,init=[acc])", "iv is index (1=yes)", bool(f) and f[0][0] == "index")
    out = readings["k_init_yield"][0]
    v(273, "range(0,15,1,init=[acc])", "output (expect 105)", -1 if out is None else out, claimed=105, unit="value")
    out = readings["k_init_i64"][0]
    v(273, "range(Int64..., init=[acc])", "output (expect 105)", -1 if out is None else out, claimed=105,
      unit="value")
    out, err, origin, _ = readings["k_init_rebind"]
    v(273, "range(0,15,1,init=[acc]), non-yielded rebind", "compiled and ran (1=yes)", err is None)
    v(273, "range(0,15,1,init=[acc]), non-yielded rebind",
      "rejected at compile: 'operand does not dominate this use' (1=yes)", "does not dominate" in (err or ""))
    v(273, "range(0,15,1,init=[acc]), non-yielded rebind", "rebound name after loop (1000=not carried, 1105=carried, "
      "-1=did not compile)", -1 if out is None else out, unit="value")

    # 276: init= with Python-int bounds keeps scf.for and iter_args; None before runtime for/if/while raises
    f = fors("k_init_yield")
    v(276, "range(0,15,1,init=[acc])", "scf.for keeps iter_args (1=yes)", bool(f) and f[0][1])
    for name, form in (("k_none_for", "None before runtime for"), ("k_none_if", "None before runtime if/else"),
                       ("k_none_while", "None before runtime while")):
        err = readings[name][1] or ""
        v(276, form, "raises TypeError (1=yes)", err.startswith("TypeError"))
        print(f"    {name}: {err[:400]}")

    facts = {f"{p['place']['form']} | {p['what']}": p["median"] for p in points}
    return {"points": points, "finding": "; ".join(f"{k} = {x:g}" for k, x in facts.items()),
            "errors": {k: (r[1] or "")[:600] for k, r in readings.items()}}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"], indent=1))
