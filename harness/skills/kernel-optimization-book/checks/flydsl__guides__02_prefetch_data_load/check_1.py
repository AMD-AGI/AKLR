"""flydsl/guides.md, section prefetch-data-load: the compiler facts (final ISA, MLIR, binary metadata).

  line 82 (E3): "a `range(..., init=)` loop that issues the next round's `buffer_load` before computing gets
      `vmcnt(1)`, not `vmcnt(0)`, before the compute; a `vmcnt(0)` before the back edge, where the ISA has one,
      still ends the overlap at the iteration boundary."
      E3: minimal FlyDSL loop, one buffer_load_dword and one add per round, runtime unrolling off.
  line 68: "don't let both the init value and the yielded value be bare fx.ptr_load results. LLVM folded the phi
      of two loads into one load at the use ... Pass the prologue load through a .select ..."
  line 58: "range(..., init=...) lowers to scf.for ...; Python-int bounds are fine, as are fx.Index, fx.Int32 and
      fx.Int64 ... A plain range(...) without init= also lowers to scf.for and carries every name the body
      reassigns"
  line 79: "In FlyDSL v0.3.2 maxnreg does not cap them at all, and a cap set through the amdgpu-num-vgpr
      attribute turns into spills"

Each fact is a kb.value: a count read from the dumped final ISA / MLIR / metadata (wait count N of vmcnt(N), -1
when there is no wait; 1/0 flags). Every kernel's output is checked against torch (max abs error a point too).
No timing: none of these statements is about time (check_2.py times the loops).
"""
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
META = {"order": "flydsl__guides__02_prefetch_data_load", "page": "flydsl/guides.md",
        "statements": [82, 68, 58, 79]}

DUMP = tempfile.mkdtemp(prefix="kbcheck_prefetch_")
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = DUMP
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"


def _dump(name, call):
    for d in Path(DUMP).iterdir():
        if d.name.startswith(name):
            shutil.rmtree(d)
    err = None
    try:
        call()
        import torch
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    found = {"origin": "", "isa": "", "err": err}
    for d in Path(DUMP).iterdir():
        if d.name.startswith(name):
            if (d / "00_origin.mlir").exists():
                found["origin"] = (d / "00_origin.mlir").read_text()
            if (d / "22_final_isa.s").exists():
                found["isa"] = (d / "22_final_isa.s").read_text()
    return found


def _loop(isa):
    """The longest loop body of the ISA (label .. backward s_cbranch to it), as a list of instruction lines."""
    lines = [l.strip() for l in isa.splitlines()]
    best = []
    for j, l in enumerate(lines):
        m = re.match(r"s_cbranch_\w+\s+(\.LBB\d+_\d+)", l)
        if m:
            lab = m.group(1) + ":"
            if lab in lines[:j]:
                i = lines.index(lab)
                body = [x for x in lines[i + 1:j + 1] if x and not x.startswith((";", "."))]
                if len(body) > len(best):
                    best = body
    return best


def _facts(body):
    adds = [i for i, l in enumerate(body) if re.match(r"v_(pk_)?add_f32", l)]
    loads = [i for i, l in enumerate(body) if re.match(r"(buffer|global)_load", l)]
    waits = [(i, int(m.group(1))) for i, l in enumerate(body) for m in [re.search(r"vmcnt\((\d+)\)", l)] if m]
    first_add = adds[0] if adds else -1
    before = [w for i, w in waits if i < first_add]
    last_add = adds[-1] if adds else len(body)
    after = [w for i, w in waits if i > last_add]
    return {
        "wait_before_compute": float(before[-1]) if before else -1.0,  # N of the last vmcnt(N) before the first add
        "vmcnt0_after_compute_before_back_edge": 1.0 if 0 in after else 0.0,
        "loads_in_body": float(len(loads)),
        "load_issued_before_compute": 1.0 if loads and adds and loads[0] < first_add else 0.0,
        "vmcnt_values": " ".join(str(w) for _, w in waits),
    }


def run():
    import torch
    import loops
    kb.take_gpu()
    points = []

    def v(line, place, what, x, claimed=None, unit="count", original=False, **extra):
        points.append(kb.value(dict(op="flydsl_isa", **place), [float(x)], what=what, claimed=claimed, unit=unit,
                               line=line, original=original, **extra))

    n = 8
    # ---- line 82 and 68: the minimal loops --------------------------------------------------------------------
    for load, vec, unroll in (("buffer_load", 1, 1), ("buffer_load", 4, 1), ("buffer_load", 1, None),
                              ("buffer_load", 4, None), ("global_load", 1, 1), ("global_load", 4, 1)):
        kinds = ("plain", "prefetch") if load == "buffer_load" else ("plain", "bare", "select", "bare2")
        x = torch.randn(n * 64 * vec, dtype=torch.float32, device="cuda")
        want = x.view(n, 64 * vec).sum(0)
        for kind in kinds:
            o = torch.zeros(64 * vec, dtype=torch.float32, device="cuda")
            if load == "buffer_load":
                k = loops.make(kind, unroll=unroll, stride=64 * vec, vec=vec)
                got = _dump("k_" + kind, lambda: loops.launcher(k, 1, 64)(x, o, n, torch.cuda.current_stream()))
            else:
                k = loops.make_ptr(kind, unroll=unroll, stride=64 * vec, vec=vec)
                got = _dump("k_ptr_" + kind, lambda: loops.launcher_ptr(k, 1, 64)(x.data_ptr(), o, n,
                                                                                   torch.cuda.current_stream()))
            body = _loop(got["isa"])
            f = _facts(body)
            err = float((o - want).abs().max())
            form = {"plain": "load then add", "prefetch": "next round's load issued before the add (1 ahead)",
                    "bare": "1 ahead, init and yield bare ptr_load", "select": "1 ahead, prologue load via .select",
                    "bare2": "2 ahead, bare ptr_load"}[kind]
            place = {"load": f"{load}_dword{'x4' if vec == 4 else ''}", "loop": form,
                     "unroll": "off" if unroll == 1 else "llvm default", "trip": "runtime"}
            print(place, f, "err", err, got["err"], "\n   ", "\n    ".join(body), flush=True)
            orig = load == "buffer_load" and vec == 1 and unroll == 1
            line = 82 if load == "buffer_load" else 68
            v(line, place, "max abs error vs torch", err if got["err"] is None else 1e9, unit="value")
            claimed = 1 if (load == "buffer_load" and kind == "prefetch") else None  # plain: the page says vmcnt(0)
            v(line, place, "N of the vmcnt(N) before the add (-1 = no wait)", f["wait_before_compute"],
              claimed=claimed, original=orig, vmcnt=f["vmcnt_values"])
            v(line, place, "vmcnt(0) after the add, before the back edge (1=yes)",
              f["vmcnt0_after_compute_before_back_edge"], original=orig)
            v(line, place, "the loop's load issued after the add (1=data carried, prefetch kept)",
              0.0 if f["load_issued_before_compute"] else 1.0, original=orig)
            if line == 68 and kind != "plain":
                v(82, place, "N of the vmcnt(N) before the add (-1 = no wait)", f["wait_before_compute"],
                  vmcnt=f["vmcnt_values"])

    # ---- line 58: loop forms -> scf.for -----------------------------------------------------------------------
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int32
    from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor

    def mk(bound):
        if bound == "plain range, Int32 runtime":
            @flyc.kernel
            def k_lf(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
                x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
                acc = fx.Float32(0.0)
                for i in range(fx.Int32(0), n, fx.Int32(1)):
                    acc = acc + fx.Float32(x[i])
                o[fx.thread_idx.x] = acc
            return k_lf
        def bounds(n):
            if bound == "init=, Python int":
                return 0, 15, 1
            if bound == "init=, fx.Index":
                return fx.Index(0), fx.Index(15), fx.Index(1)
            if bound == "init=, fx.Int32 runtime":
                return fx.Int32(0), n, fx.Int32(1)
            return fx.Int64(0), fx.Int64(15), fx.Int64(1)

        @flyc.kernel
        def k_lf(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
            x = ptr_buf_tensor(x_ptr, fx.Float32); o = ptr_buf_tensor(o_ptr, fx.Float32)
            acc = fx.Float32(0.0)
            lo, hi, st = bounds(n)
            for i, s in range(lo, hi, st, init=[acc]):
                r = yield [s[0] + fx.Float32(x[fx.Int32(i)])]
            o[fx.thread_idx.x] = fx.Float32(r)
        return k_lf

    def lf_launch(k):
        @flyc.jit
        def launch(x_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32, stream: fx.Stream):
            k(x_ptr, o_ptr, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
        return launch

    x = torch.arange(16, dtype=torch.float32, device="cuda")
    for bound in ("init=, Python int", "init=, fx.Index", "init=, fx.Int32 runtime", "init=, fx.Int64",
                  "plain range, Int32 runtime"):
        o = torch.full((64,), -1.0, dtype=torch.float32, device="cuda")
        k = mk(bound)
        got = _dump("k_lf", lambda: lf_launch(k)(x, o, 15, torch.cuda.current_stream()))
        fors = [l for l in got["origin"].splitlines() if "scf.for " in l]
        print(bound, got["err"], fors, flush=True)
        place = {"loop": bound}
        v(58, place, "scf.for ops in origin MLIR", len(fors), claimed=1, original=True)
        v(58, place, "scf.for carries iter_args (1=yes)", 1.0 if any("iter_args" in l for l in fors) else 0.0)
        v(58, place, "output, sum x[0:15] (expect 105; -1 = failed)",
          -1.0 if got["err"] else float(o[0].item()), claimed=105, unit="value", error=(got["err"] or "")[:300])

    # ---- line 79 and 72: register caps and the compiler's occupancy report -------------------------------------
    import importlib
    autotune = importlib.import_module("flydsl.autotune")
    try:
        autotune.Config(maxnreg=32)
        raised = 0.0
        msg = ""
    except Exception as e:  # noqa: BLE001
        raised, msg = 1.0, f"{type(e).__name__}: {e}"
    print("maxnreg:", msg, flush=True)
    v(79, {"knob": "autotune.Config(maxnreg=32)", "flydsl": "0.5.0"}, "raises (1=yes; v0.5.0 removed the knob)",
      raised, message=msg[:300])

    def meta(isa, key):
        m = re.search(key, isa)
        return float(m.group(1)) if m else -1.0

    x = torch.randn(64 * 4 * 64, dtype=torch.float32, device="cuda")
    for live, cap in ((24, None), (24, 96), (24, 64), (24, 48), (24, 32), (48, None), (48, 128), (48, 96)):
        o = torch.zeros(256, dtype=torch.float32, device="cuda")
        attrs = None if cap is None else {"llvm.passthrough": [["amdgpu-num-vgpr", str(cap)]]}
        k = loops.make_fat(live)
        got = _dump("k_fat", lambda: loops.launcher_fat(k, attrs)(x, o, 1, torch.cuda.current_stream()))
        isa = got["isa"]
        vg = meta(isa, r"\.vgpr_count:\s+(\d+)")
        ag = meta(isa, r"\.agpr_count:\s+(\d+)")
        spill = meta(isa, r"\.vgpr_spill_count:\s+(\d+)")
        occ = meta(isa, r";\s*Occupancy:\s*(\d+)")
        xs = x.view(64, 64, 4)[:live]
        acc = xs[0] * xs[live - 1]
        for j in range(live):
            for kk in range(j + 1, live):
                acc = acc + xs[j] * xs[kk]
        err = float((o.view(64, 4) - acc).abs().max() / acc.abs().max())
        print("fat", live, cap, vg, ag, spill, occ, err, got["err"], flush=True)
        place = {"kernel": f"{live} live dwordx4", "amdgpu-num-vgpr": cap or "none"}
        v(79, place, "vgpr_count", vg)
        v(79, place, "vgpr_spill_count", spill)
        v(79, place, "rel error vs torch", err if got["err"] is None else 1e9, unit="value")
    return {"points": points, "finding": "wait counts, carried registers, loop forms, register caps read from the "
                                         "final ISA of minimal FlyDSL kernels on this stack"}
