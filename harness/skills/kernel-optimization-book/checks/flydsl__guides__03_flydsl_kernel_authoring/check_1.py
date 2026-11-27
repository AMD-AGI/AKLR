"""flydsl/guides.md § flydsl-kernel-authoring, unmarked statements (no evidence ids):

line 99: "range(..., init=...) always emits a runtime scf.for, whatever the bounds' type; only what you yield is
carried. Python-int bounds are fine: the rewriter turns them into index constants and neither unrolls the loop nor
drops init= ...; range_constexpr is the form that unrolls. A plain range without init= takes a Python int or fx.Int32
bound, and fx.Int64 raises TypeError there."

line 100: "make_buffer_tensor builds the V# descriptor for you, but by default it does not bound the tensor
(num_records = 0xFFFFFFFF); pass max_size=False (size from the layout) or num_records_bytes= when an access past the
end must be dropped."

Not timings: each variant is compiled in a fresh process with the disk cache off and the IR dumped; the readings
are the count of scf.for / iter_args in the first IR dump, the kernel's output, and whether it raised. The buffer
variants view the first 16 of 64 int32 (values 0..63), load element 32 and element 8, and store 777 to element 40.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__guides__03_flydsl_kernel_authoring", "page": "flydsl/guides.md", "statements": [99, 100]}
HERE = Path(__file__).resolve().parent


def variant(kind):
    dump = tempfile.mkdtemp(prefix=f"kb272_{kind}_")
    env = dict(os.environ, FLYDSL_RUNTIME_ENABLE_CACHE="0", FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=dump)
    out = subprocess.run([sys.executable, str(HERE / "variant.py"), kind, dump], env=env, capture_output=True,
                         text=True, timeout=300)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"{kind}: no result\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")


def reading(points, place, x, *, what, want, **extra):
    """The raw reading, and beside it 1 if it equals what the statement says (a claim of 0 has no % off)."""
    points.append(kb.value(place, [x], what=what, unit="value", claimed=want or None, **extra))
    points.append(kb.value(place, [1.0 if x == want else 0.0], what=f"{what}: equals the statement's {want:g} "
                           "(1 = yes)", unit="flag", claimed=1.0, **extra))


def run():
    points, seen = [], {}
    loops = {"init_pyint": "range(0, 8, 1, init=[acc]), Python-int bounds",
             "init_i32": "range(fx.Int32(0), n, fx.Int32(1), init=[acc]), runtime i32 bound",
             "plain_pyint": "range(8), no init", "plain_i32": "range(fx.Int32(8)), no init",
             "plain_i64": "range(fx.Int64(8)), no init", "constexpr": "range_constexpr(8)"}
    for kind, form in loops.items():
        r = seen[kind] = variant(kind)
        place = {"op": "flydsl_loop", "form": form, "flydsl": "0.5.0"}
        raised = 1.0 if r.get("error") == "TypeError" else 0.0
        reading(points, place, raised, what="raises TypeError (1 = yes)", want=1.0 if kind == "plain_i64" else 0.0,
                line=99, original=True)
        if "error" not in r:
            reading(points, place, float(r["scf_for"]), what="scf.for ops in 00_origin.mlir",
                    want=0.0 if kind == "constexpr" else 1.0, line=99, original=True)
            reading(points, place, float(r["iter_args"]), what="scf.for with iter_args in 00_origin.mlir",
                    want=0.0 if kind == "constexpr" else 1.0, line=99, original=True)
            reading(points, place, float(r["c"][0]), what="loop result (sum 0..7 = 28)", want=28.0, line=99,
                    original=True)
    bufs = {"buf_default": "make_buffer_tensor(V)", "buf_max_size_false": "make_buffer_tensor(V, max_size=False)",
            "buf_num_records": "make_buffer_tensor(V, num_records_bytes=64)"}
    for kind, form in bufs.items():
        r = seen[kind] = variant(kind)
        bounded = kind != "buf_default"
        place = {"op": "flydsl_buffer", "form": form, "arch": "gfx950", "flydsl": "0.5.0", "view_elems": 16}
        reading(points, place, float(r["c"][0]), what="load of element 32, past the view (A[32] = 32)",
                want=0.0 if bounded else 32.0, line=100, original=True)
        reading(points, place, float(r["c"][1]), what="load of element 8, inside the view", want=8.0, line=100,
                original=True)
        reading(points, place, float(r["a40"]), what="A[40] after a store of 777 past the view",
                want=40.0 if bounded else 777.0, line=100, original=True)
    again = variant("buf_default")  # control: the same variant twice reads the same
    reading(points, {"op": "flydsl_buffer", "form": "make_buffer_tensor(V), second process", "arch": "gfx950",
                     "flydsl": "0.5.0", "view_elems": 16}, float(again["c"][0]),
            what="load of element 32, past the view (A[32] = 32)", want=float(seen["buf_default"]["c"][0]),
            line=100, control=True)
    return {"points": points, "variants": seen,
            "finding": "FlyDSL 0.5.0 on gfx950: every range with init= (Python-int or i32 bounds) and every plain "
                       "range emits one scf.for with iter_args and sums 0..7 to 28; range_constexpr emits none; "
                       "range(fx.Int64) raises TypeError. make_buffer_tensor's default descriptor has num_records "
                       "4294967295 and a load/store past the view goes through; max_size=False and "
                       "num_records_bytes=64 put 64 in the descriptor, the past-end load reads 0 and the store is "
                       "dropped."}
