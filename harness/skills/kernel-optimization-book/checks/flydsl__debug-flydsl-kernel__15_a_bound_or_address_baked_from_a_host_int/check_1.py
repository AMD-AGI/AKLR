"""flydsl/debug-flydsl-kernel.md, section "A bound or address baked from a host integer", lines 216 (E3) and 223 (E4).

216: "Signature: part of the output is wrong, only for shapes run after the first one compiled. A byte bound baked
     from the first shape leaves everything past that byte count unwritten, and only in larger shapes, so it hides
     when shapes run largest first and a single-shape test passes. A baked stride sends rows to the wrong offsets --
     some left unwritten, others holding wrong values -- in every order (E3). The decisive experiment is to run the
     same shapes in reverse order ..."
223: "Fix: derive every quantity that varies with the shape from the kernel's traced arguments ... pass them as
     fx.Constexpr arguments or closure scalars: the cache key hashes source and those values, not the IR
     (jit_function.py:563-593, 1301-1302), so a vector width read from a closure dict reuses the first compiled
     binary (E4)."
E3: [2026-11, gfx950, FlyDSL 0.3.2] four shapes (64 KiB-4 MiB of output) in one process, value from a closure dict:
    num_records_bytes largest first all correct, smallest first each later shape unwritten from byte 65536 on, no
    wrong value; a stride, in each of three orders: every later shape unwritten and wrong in places; each shape alone
    correct (2-D store kernel).
E4: [2026-11, gfx950, FlyDSL 0.3.2] vector width 4 and 8 compile to 2 and 4 buffer_load_dwordx4; width from a closure
    dict compiled at 4, then 8 requested in a new process sharing the cache directory or through a second factory
    call in one process: the width-4 binary ran; width from a closure int: recompiled (element-wise add kernel).

What is measured (probe/kern.py, probe/probe.py): a 2-D int32 store kernel Y[r, c] = X[r, c] (grid cols/256 x rows),
output prefilled with -1, at four shapes 64x256 .. 512x2048 (64 KiB .. 4 MiB), in one process in three orders,
and each shape alone; the bound (`num_records_bytes` of Y) or the store's row stride is read from a closure dict
the host updates per shape; the fix arm takes both from traced fx.Int32 arguments. Counted per shape: unwritten
elements (-1), wrong elements, first unwritten byte. And an element-wise add Z = X + Y with W int32 a thread
(W/4 dwordx4 loads per input) whose W comes from a closure dict, a closure int or a Constexpr argument; W is
changed 4 -> 8 on the same jit object, through a second factory call, or in a second process sharing
FLYDSL_RUNTIME_CACHE_DIR; the width that ran is read from the output (8 requested but half the elements unwritten
= the width-4 binary ran). Every scenario runs in fresh subprocesses with a new cache directory, on two launch
paths: FlyDSL's own JitFunction.__call__ ("flydsl") and AKLR's launch cache (aklr/core/jit/flydsl_cache.py, which
kb.load_dir / FlyDSLBuilder install for AKLR's kernels: "aklr"). The installed FlyDSL is 0.5.0, not the page's 0.3.2.
One control: a delivered FlyDSL GEMM loaded twice, timed under two labels.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__15_a_bound_or_address_baked_from_a_host_int",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [216, 223]}
HERE = Path(__file__).resolve().parent
PROBE = HERE / "probe" / "probe.py"
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = [(64, 256), (128, 512), (256, 1024), (512, 2048)]
ORDERS = {"smallest first": [0, 1, 2, 3], "largest first": [3, 2, 1, 0], "mixed 256K,4M,64K,1M": [1, 3, 0, 2]}


def _env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLYDSL_")}
    env["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="kb15cache_")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra or {})
    return env


def _proc(steps, path, env):
    r = subprocess.run([sys.executable, str(PROBE), json.dumps(steps), path], env=env, capture_output=True,
                       text=True, timeout=300)
    line = [l for l in r.stdout.splitlines() if l.startswith("KBPROBE ")]
    if not line:
        raise RuntimeError(f"probe failed: {r.stdout[-1500:]} {r.stderr[-2500:]}")
    return json.loads(line[-1][8:])


def _store_steps(mode, idx):
    return [{"op": "store", "mode": mode, "rows": SHAPES[i][0], "cols": SHAPES[i][1]} for i in idx]


def _predict(mode, idx):
    """The page's prediction per shape: (unwritten?, wrong?)."""
    out = []
    for pos, i in enumerate(idx):
        if mode == "traced" or pos == 0:
            out.append((False, False))
        elif mode == "bound_dict":
            out.append((i > idx[0], False))  # only shapes larger than the first one compiled
        else:
            out.append((True, True))
    return out


def run():
    points, notes = [], []
    for path in ("aklr", "flydsl"):
        for mode in ("bound_dict", "stride_dict", "traced"):
            for order, idx in ORDERS.items():
                reads = _proc(_store_steps(mode, idx), path, _env())
                pred = _predict(mode, idx)
                place = {"op": "flydsl_store2d", "value_source": mode, "shape_order": order, "launch_path": path,
                         "flydsl": "0.5.0"}
                # counted as shapes without the fault (never 0: the first shape is always right), so a claim of 4
                # means "no shape affected"
                got_un = sum(r["unwritten"] == 0 for r in reads)
                got_wr = sum(r["wrong"] == 0 for r in reads)
                points.append(kb.value(place, [float(got_un)], what="shapes of 4 fully written",
                                       claimed=float(sum(not p[0] for p in pred)), unit="shapes", tolerance_pct=0.0,
                                       line=216))
                points.append(kb.value({**place, "count": "wrong"}, [float(got_wr)],
                                       what="shapes of 4 with no wrong (written, not X) element",
                                       claimed=float(sum(not p[1] for p in pred)), unit="shapes", tolerance_pct=0.0,
                                       line=216))
                if mode == "bound_dict" and order == "smallest first":
                    firsts = [r["first_unwritten_byte"] for r in reads[1:]]
                    points.append(kb.value({**place, "count": "first unwritten byte, later shapes"},
                                           [float(f) for f in firsts], what="first unwritten byte of each later shape",
                                           claimed=65536.0, unit="bytes", tolerance_pct=0.0, line=216))
                notes.append(f"{path} {mode} {order}: " + ", ".join(
                    f"{r['bytes'] // 1024}K un={r['unwritten']} wr={r['wrong']} first={r['first_unwritten_byte']}"
                    for r in reads))
        for mode in ("bound_dict", "stride_dict"):
            good = 0
            for i in range(len(SHAPES)):
                r = _proc(_store_steps(mode, [i]), path, _env())[0]
                good += r["unwritten"] == 0 and r["wrong"] == 0
            points.append(kb.value({"op": "flydsl_store2d", "value_source": mode, "shape_order": "each shape alone",
                                    "launch_path": path, "flydsl": "0.5.0"}, [float(good)],
                                   what="shapes of 4 correct when run alone", claimed=4.0, unit="shapes",
                                   tolerance_pct=0.0, line=216))
            notes.append(f"{path} {mode} each alone: {good} of 4 correct")

    # line 223 / E4: vector width
    n = 1 << 20
    for path in ("aklr", "flydsl"):
        scen = [
            ("dict", "same jit object, cfg['w'] 4 -> 8", [[{"op": "add", "source": "dict", "w": 4, "n": n},
                                                          {"op": "add", "source": "dict", "w": 8, "n": n}]], 4),
            ("dict", "second factory call", [[{"op": "add", "source": "dict", "w": 4, "n": n},
                                              {"op": "add", "source": "dict", "w": 8, "n": n, "fresh": True}]], 4),
            ("dict", "second process sharing the cache", [[{"op": "add", "source": "dict", "w": 4, "n": n}],
                                                          [{"op": "add", "source": "dict", "w": 8, "n": n}]], 4),
            ("closure int", "second factory call", [[{"op": "add", "source": "scalar", "w": 4, "n": n},
                                                     {"op": "add", "source": "scalar", "w": 8, "n": n,
                                                      "fresh": True}]], 8),
            ("closure int", "second process sharing the cache", [[{"op": "add", "source": "scalar", "w": 4, "n": n}],
                                                                 [{"op": "add", "source": "scalar", "w": 8, "n": n}]],
             8),
            ("Constexpr argument", "same jit object, argument 4 -> 8",
             [[{"op": "add", "source": "constexpr", "w": 4, "n": n},
               {"op": "add", "source": "constexpr", "w": 8, "n": n}]], 8),
        ]
        for source, change, procs, predicted in scen:
            env = _env()
            reads = []
            for steps in procs:
                reads += _proc(steps, path, env)
            if reads[0]["unwritten"] or reads[0]["wrong"] or any(r["wrong"] for r in reads):
                raise RuntimeError(f"add probe wrong: {reads}")
            last = reads[-1]
            ran = 8 if last["unwritten"] == 0 else 4 if last["unwritten"] == n // 2 else -1
            points.append(kb.value({"op": "flydsl_add_width", "width_source": source, "change": change,
                                    "launch_path": path, "flydsl": "0.5.0"}, [float(ran)],
                                   what="vector width of the binary that ran after 8 was requested (4 = stale)",
                                   claimed=float(predicted), unit="width", tolerance_pct=0.0, line=223))
            notes.append(f"{path} width {source} / {change}: ran {ran} (page {predicted})")

    # E4: dwordx4 loads in the final ISA at width 4 and 8 (Constexpr, separate compiles)
    for w, claimed in ((4, 2), (8, 4)):
        dump = tempfile.mkdtemp(prefix="kb15dump_")
        _proc([{"op": "add", "source": "constexpr", "w": w, "n": n}], "flydsl",
              _env({"FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": dump}))
        isa = next(Path(dump).rglob("*final_isa.s")).read_text()
        count = sum(l.strip().startswith("buffer_load_dwordx4") for l in isa.splitlines())
        points.append(kb.value({"op": "flydsl_add_width", "width_source": "Constexpr argument", "width": w,
                                "flydsl": "0.5.0"}, [float(count)], what="buffer_load_dwordx4 in the final ISA",
                               claimed=float(claimed), unit="instructions", tolerance_pct=0.0, line=223))
        notes.append(f"width {w}: {count} buffer_load_dwordx4")

    # control: one binary under two labels
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    one, two = kb.load_impl(GEMM), kb.load_impl(GEMM)
    case = task.cases[0]
    kb.accuracy(task, one.run, case)
    times = kb.time_kernels(task, case, {"gemm load 1": one.run, "gemm load 2": two.run})
    points.append(kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": 1}, times["gemm load 1"], times["gemm load 2"],
                           labels=("gemm load 1", "gemm load 2 (same source)"), control=True, line=216))
    return {"points": points, "finding": "; ".join(notes)}
