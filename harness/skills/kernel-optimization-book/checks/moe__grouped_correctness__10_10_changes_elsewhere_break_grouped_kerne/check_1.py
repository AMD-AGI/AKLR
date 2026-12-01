"""moe/grouped_correctness.md section 10, line 147:
"Rerun the grouped gates after changing a dense kernel or a shared helper. (field, E14) A dense kernel stopped
importing a module constant that the grouped kernel imported through it, so the grouped module no longer loaded.
(field, E15) Separately, a test suite reported 2108 passes while a grouped module failed to import, because its
cases ran other backends. Add an import smoke for every grouped module and a build smoke for every launch mode."

E14/E15 happened in the Turbo fork (not on this machine). What is measured here is the instruction's premise on
this stack: does an import/build smoke over the grouped (MoE) kernels and modules that are here find any that do not
load, which no per-kernel accuracy gate run on another kernel would show? Values are counts (CPU only, no compile:
AKLR's builder imports a kernel's entry point), plus the timing control every check carries."""
import sys; sys.path.insert(0, "/exp")
import csv, importlib, json, pkgutil
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_correctness__10_10_changes_elsewhere_break_grouped_kerne",
        "page": "moe/grouped_correctness.md", "statements": [147]}

INDEX_ROOT = Path("/exp/aklr/aklr/plugins")
GROUPED_OPS = ("fused_moe", "moe")  # op dir names, and any 'models'/'layers' impl whose name says moe


def delivered_impls():
    for path in sorted(INDEX_ROOT.rglob("impls/**/*.json")):
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        if "kernel" in d:
            yield path, d


def run():
    points, notes = [], []
    # 1. build smoke over every delivered grouped/MoE kernel definition
    total = empty = failed = unmet = 0
    failed_names = []
    all_total = all_empty = 0
    for path, d in delivered_impls():
        all_total += 1
        no_src = not d["kernel"].get("sources")
        all_empty += no_src
        name = d.get("name", "") + " " + str(d.get("op_type", ""))
        if "moe" not in name.lower():
            continue
        total += 1
        empty += no_src
        try:
            kb.load_impl(path)
        except Exception as exc:
            if "kernel.requires is not met" in str(exc):
                unmet += 1
                continue
            failed += 1
            failed_names.append(f"{path.relative_to(INDEX_ROOT)}: {type(exc).__name__}: {str(exc)[:120]}")
    place = {"op": "fused_moe and *moe* models", "probe": "AKLR build (import entry point)"}
    points.append(kb.value(place, [float(total)], unit="count", what="delivered MoE kernel definitions", line=147))
    points.append(kb.value(place, [float(failed)], unit="count", what="of them that fail to build", line=147))
    points.append(kb.value(place, [float(unmet)], unit="count",
                           what="of them refused for an unmet kernel.requires (AKLR skips them: not a defect)", line=147))
    points.append(kb.value(place, [float(empty)], unit="count", what="of them that carry no source file", line=147))
    points.append(kb.value({"op": "all", "probe": "definition JSON"}, [float(all_empty)], unit="count",
                           what=f"delivered definitions (of {all_total}) that carry no source file", line=147))
    notes.append(f"MoE definitions: {total}, fail to build: {failed}, requires unmet: {unmet}, no sources: {empty}; "
                 f"all definitions: {all_total}, no sources: {all_empty}")
    # 2. import smoke over aiter's grouped / MoE FlyDSL host modules (what the baseline side imports)
    import aiter.ops.flydsl as fly
    mods = [m.name for m in pkgutil.iter_modules(fly.__path__)
            if any(s in m.name for s in ("moe", "grouped"))]
    bad = []
    for name in mods:
        try:
            importlib.import_module(f"aiter.ops.flydsl.{name}")
        except Exception as exc:
            bad.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
    place = {"op": "aiter.ops.flydsl moe/grouped modules", "probe": "python import"}
    points.append(kb.value(place, [float(len(mods))], unit="count", what="modules", line=147))
    points.append(kb.value(place, [float(len(bad))], unit="count", what="modules that fail to import", line=147))
    notes.append(f"aiter flydsl moe/grouped modules: {len(mods)}, fail to import: {len(bad)}")
    # 3. the ruler's control (same arm twice) on one delivered dense GEMM
    tmpl = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
    task = kb.Task(kb.schema_text(tmpl, workloads=[{"m": 16}]))
    k = kb.load_impl(tmpl)
    case = task.cases[0]
    t = kb.time_kernels(task, case, {"delivered": k.run, "delivered again": k.run})
    points.append(kb.point({"op": "gemm", "n": 1024, "k": 4096, "m": 16}, t["delivered"], t["delivered again"],
                           labels=("delivered", "delivered again"), control=True, line=147))
    print("\n".join(notes + failed_names + bad))
    return {"points": points, "finding": "; ".join(notes), "build_failures": failed_names, "import_failures": bad}
