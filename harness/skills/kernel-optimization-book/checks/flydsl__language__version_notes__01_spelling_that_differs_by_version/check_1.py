"""flydsl/language/version_notes.md, section "Spelling that differs by version" (lines 47, 48, 49, 53).

line 47 (E2): "| `fx.rocdl.make_buffer_tensor(t)` with `fx.rocdl.BufferCopy32b/64b/128b()` atoms, or raw
  `fx.rocdl.raw_ptr_buffer_load` / `raw_ptr_buffer_store` | `from flydsl.expr import buffer_ops` (0.2.4): `ImportError`;
  the module moved to the repo's `kernels/common/buffer_ops.py`, which the wheel does not ship | 0.3.0 ..."
line 48 (E2): "| `fx.Vector` methods, or `flydsl._mlir.dialects.vector` | `flydsl.expr.vector` / `fx.vector` (0.2.4): module
  gone | 0.3.0 ..."
line 49 (E2): "| typed `fx.Int32` / `fx.Float32` (`fx.arith.ArithValue` still resolves) | `fx.ArithValue` (0.2.4,
  deprecated): `AttributeError` | 0.3.0 ..."
line 53 (E3): "| `fx.rocdl.BufferCopyLDS32b()`, or `BufferCopyLDS128b()` on gfx950 | `BufferCopyLDS64b()`: raises in 0.3.2;
  up to 0.3.1 it verified, then failed instruction selection, so no copy happened | 0.3.2 ..."
E2, E3: 2026-10, gfx950, FlyDSL 0.3.2, N=1, compile-only.

No timing: a statement of this section is decided by what a spelling does on the installed FlyDSL wheel (here
0.5.0; no 0.2.4-0.3.2 wheel is on this machine). Each place is one fresh Python process running one mode of
spelling_probe.py: the import/attribute probe, or a one-wave kernel that is compiled for and run on this gfx950 and
whose output is compared bit for bit with its input (so "works" means the copy happened, not only that it
compiled). For the LDS DMA atoms the dumped ISA's `buffer_load_* ... lds` lines are read too. Each value is 1.0
when the observation is what the page says and 0.0 otherwise; the observation itself is in `observed`.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__language__version_notes__01_spelling_that_differs_by_version",
        "page": "flydsl/language/version_notes.md", "statements": [47, 48, 49, 53]}
HERE = Path(__file__).resolve().parent


def probe(*args) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLYDSL_") and k not in ("ARCH", "COMPILE_ONLY")}
    env["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    with tempfile.TemporaryDirectory() as tmp:
        env.update({"FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": str(Path(tmp) / "dump")})
        done = subprocess.run([sys.executable, str(HERE / "spelling_probe.py"), *args], env=env, cwd=tmp,
                              capture_output=True, text=True, timeout=300)
    line = [l for l in done.stdout.splitlines() if l.startswith("PROBE ")]
    if line:
        return json.loads(line[-1][len("PROBE "):])
    # no PROBE line: the process died (an MLIR assertion aborts it) -- that is the observation
    tail = (done.stderr.strip().splitlines() or ["?"])[-1]
    return {"aborted": True, "returncode": done.returncode, "error": ("Assertion: " if "Assertion" in tail else "")
            + tail[-200:]}


# (line, place name, probe args, {observed key: what the page says it is})
IMPORT_EXPECT = [
    (47, {"from flydsl.expr import buffer_ops": "ImportError", "import kernels.common.buffer_ops":
          "ModuleNotFoundError", "wheel ships kernels/common/buffer_ops.py": False,
          "fx.rocdl.make_buffer_tensor": "ok", "fx.rocdl.raw_ptr_buffer_load": "ok",
          "fx.rocdl.raw_ptr_buffer_store": "ok"}),
    (48, {"import flydsl.expr.vector": "ModuleNotFoundError", "fx.vector": "AttributeError", "fx.Vector": "ok",
          "import flydsl._mlir.dialects.vector": "ok"}),
    (49, {"fx.ArithValue": "AttributeError", "fx.arith.ArithValue": "ok", "fx.Int32": "ok", "fx.Float32": "ok"}),
    (53, {"BufferCopyLDS64b()": "ValueError"}),
]
KERNELS = [
    (47, "make_buffer_tensor + BufferCopy32b round trip", ("copy", "32"), {"match": True}),
    (47, "make_buffer_tensor + BufferCopy64b round trip", ("copy", "64"), {"match": True}),
    (47, "make_buffer_tensor + BufferCopy128b round trip", ("copy", "128"), {"match": True}),
    (47, "raw_ptr_buffer_load / raw_ptr_buffer_store round trip", ("raw",), {"match": True}),
    (48, "fx.Vector load, v + v, maximumf, element store", ("vector",), {"match": True}),
    (53, "BufferCopyLDS32b() global->LDS->global", ("lds", "32", "named"),
     {"match": True, "error": None, "isa_has_lds_dma": True}),
    (53, "BufferCopyLDS128b() global->LDS->global on gfx950", ("lds", "128", "named"),
     {"match": True, "error": None, "isa_has_lds_dma": True}),
    (53, "BufferCopyLDS64b() in a kernel", ("lds", "64", "named"), {"error_is_ValueError": True, "match": None}),
    # not on the page: the generic constructor with 64 bits (the page names only the 64b helper)
    (53, "BufferCopyLDS(64) in a kernel", ("lds", "64", "generic"), {"raises_python_error": True}),
]


def run():
    points, seen, version = [], {}, None
    got = probe("imports")
    version = got.get("version")
    seen["imports"] = got
    for line, expect in IMPORT_EXPECT:
        for key, want in expect.items():
            points.append(kb.value({"op": "flydsl_spelling", "probe": "imports", "read": key},
                                   [1.0 if got.get(key) == want else 0.0], what=f"{key} is as the page says",
                                   claimed=1.0, unit="agrees", observed=got.get(key), page_says=want,
                                   flydsl=version, line=line))
    for line, name, args, expect in KERNELS:
        got = probe(*args)
        got["isa_has_lds_dma"] = bool(got.get("isa_lds_loads"))
        got["error_is_ValueError"] = str(got.get("error") or "").startswith("ValueError")
        got["raises_python_error"] = bool(got.get("error")) and not got.get("aborted", False)
        seen[name] = got
        for key, want in expect.items():
            points.append(kb.value({"op": "flydsl_spelling", "probe": name, "read": key},
                                   [1.0 if got.get(key) == want else 0.0], what=f"{key} is as expected",
                                   claimed=1.0, unit="agrees", observed=got.get(key), page_says=want,
                                   flydsl=got.get("version", version), line=line))
    # control: the same 32-bit buffer round trip a second time, in a second fresh process
    again = probe("copy", "32")
    points.append(kb.value({"op": "flydsl_spelling", "probe": "control: BufferCopy32b round trip again",
                            "read": "match"}, [1.0 if again.get("match") is True else 0.0],
                           what="match is as expected", claimed=1.0, unit="agrees", observed=again.get("match"),
                           page_says=True, flydsl=version, line=47, control=True))
    held = sum(p["median"] for p in points)
    return {"points": points, "observed": seen,
            "finding": f"{held:.0f} of {len(points)} observations as the page says on FlyDSL {version}"}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
