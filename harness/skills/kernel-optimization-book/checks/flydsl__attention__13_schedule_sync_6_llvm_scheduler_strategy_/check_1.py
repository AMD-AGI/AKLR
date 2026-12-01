"""flydsl/attention.md line 184 (schedule_sync §6 LLVM scheduler strategy and options), unmarked:

"Hint layers merge shallowly and a `CompilationContext.compile_hints(...)` context wins over `jitfn.compile_hints`:
the context's `llvm_options` replaces yours whole. FlyDSL's forward launcher sets its own in such a context, so for
that kernel add the option to the launcher's hint dict and keep `{"enable-post-misched": False,
"lsr-drop-solution": True}`. Hints are part of the cache key."

The forward launcher: the fp8 dual-wave flash-attention builder (build_flash_attn_dualwave_swp_fp8_module), here as
the delivered mla_prefill kernel e3e815430c8593a9 (n_heads 12, qk 192, v 128), whose context dict on this stack is
{"enable-post-misched": True, "lsr-drop-solution": True, "disable-machine-sink": True}. Variants, one folder each,
differ only in that dict (or in one added line setting jitfn.compile_hints):
  delivered        the delivered dict
  book_pair        {"enable-post-misched": False, "lsr-drop-solution": True}            (what the page says to keep)
  ctx_maxilp_only  {"amdgpu-sched-strategy": "max-ilp"}                                 (the pair dropped)
  jit_maxilp       delivered dict in the context + jitfn.compile_hints["llvm_options"] = {max-ilp}
  ctx_plus_maxilp  delivered dict + "amdgpu-sched-strategy": "max-ilp" in the context

Part 1 (no timing): final ISA hashes (FLYDSL_DEBUG_DUMP_ASM) and new disk-cache entries per variant.
Part 2: timing of delivered / book_pair / ctx_maxilp_only at served and off-served shapes, plus a control.
"""
import difflib
import glob
import re
import hashlib
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__attention__13_schedule_sync_6_llvm_scheduler_strategy_", "page": "flydsl/attention.md",
        "statements": [184]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
            "mla_prefill_varlen_lse_prefix_no_causal_n_heads12_qk_head_dim192_v_head_dim128/e3e815430c8593a9.json")
# served workloads (4632/62932 is the AgentX round the kernel was built for) and two off the served grid
SHAPES = [(4632, 62932), (7680, 33792), (1024, 8192), (8192, 8192)]
ISA_CASE = (1024, 8192)


def _task(shapes):
    return kb.Task(kb.schema_text(TEMPLATE, workloads=[
        {"n_q": q, "n_kv": k, "n_offsets": 2} for q, k in shapes]))


def _main_isa(dump_dir):
    """The main kernel's final ISA, comments dropped and register numbers masked: compiles of one input in one
    process were seen to differ by register numbering and, once, by one s_add_i32, so a hash proves nothing."""
    files = sorted(glob.glob(f"{dump_dir}/launch_flash_attn_dualwave_swp/*final_isa*"))
    if not files:
        return None
    text = Path(files[0]).read_text()
    return [re.sub(r"\b([svat])\[?[0-9]+(:[0-9]+)?\]?", r"\1#", l) for l in text.splitlines()
            if l.strip() and not l.lstrip().startswith((";", "//", ".ident"))]


def _isa_gap(a, b):
    """Lines that differ between two masked ISAs (difflib), or -1 when one is missing."""
    if a is None or b is None:
        return -1
    return sum(1 for l in difflib.ndiff(a, b) if l[:1] in "+-")


def _pkl(cache):
    return len(glob.glob(f"{cache}/**/*.pkl", recursive=True))


def run():
    points, notes = [], []
    scratch = Path(tempfile.mkdtemp(prefix="kb245_"))

    # ---- part 1: what each hint layout compiles to -------------------------------------------------------------
    # the llvm_options FlyDSL's MlirCompiler.prepare receives (the effective hints after all layers merged)
    import flydsl.compiler.jit_function as jf
    seen = []
    prepare = jf.MlirCompiler.prepare.__func__

    def logged(cls, module, *, backend, compile_hints, link_libs=None):
        seen.append(dict(compile_hints.get("llvm_options") or {}))
        return prepare(cls, module, backend=backend, compile_hints=compile_hints, link_libs=link_libs)

    jf.MlirCompiler.prepare = classmethod(logged)
    t1 = _task([ISA_CASE])
    case1 = t1.cases[0]
    kernels, isa, opts, acc = {}, {}, {}, {}
    os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"  # a dumping compile bypasses the disk cache: every load compiles
    # the first compile of the process numbers registers differently from every later one (measured: delivered
    # twice gave two hashes, the 2nd equal to all later ones), so a throwaway compile goes first
    for name in ("warmup", "delivered", "jit_maxilp", "ctx_plus_maxilp", "ctx_maxilp_only", "book_pair"):
        folder = "delivered" if name == "warmup" else name
        os.environ["FLYDSL_DUMP_DIR"] = str(scratch / f"dump_{name}")
        seen.clear()
        k = kb.load_dir(HERE / folder)
        acc[name] = kb.accuracy(t1, k.run, case1)
        opts[name] = [o for o in seen if o]
        isa[name] = _main_isa(scratch / f"dump_{name}")
        if name in ("delivered", "book_pair", "ctx_maxilp_only"):
            kernels[name] = k
        print(name, "isa lines", None if isa[name] is None else len(isa[name]), "llvm_options", opts[name], flush=True)
    os.environ.pop("FLYDSL_DEBUG_DUMP_ASM", None)
    jf.MlirCompiler.prepare = classmethod(prepare)
    # the cache key: one disk cache, delivered first, then a variant that differs only in its hints
    cache = scratch / "cache_key"
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache)
    added = {}
    for name in ("delivered", "jit_maxilp", "ctx_plus_maxilp"):
        before = _pkl(cache)
        kb.accuracy(t1, kb.load_dir(HERE / name).run, case1)
        added[name] = _pkl(cache) - before
    print("cache entries added", added, flush=True)
    place1 = {"op": "mla_prefill", "n_q": ISA_CASE[0], "n_kv": ISA_CASE[1], "n_offsets": 2}
    delivered_opts = {"enable-post-misched": True, "lsr-drop-solution": True, "disable-machine-sink": True}

    gaps = {n: _isa_gap(isa["delivered"], isa[n]) for n in isa}

    def same(a, b):
        # under 20 differing masked lines of ~2300 is compile noise (the warm-up control reads 0-1)
        return 1.0 if 0 <= gaps[a] < 20 else 0.0

    def tv(test, x, what, claimed=None, unit="bool"):
        points.append(kb.value({**place1, "test": test}, [float(x)], what=what, claimed=claimed, unit=unit,
                               line=184))

    tv("jitfn max-ilp under the launcher's context: llvm_options compiled == the context's dict",
       float(all(o == delivered_opts for o in opts["jit_maxilp"]) and bool(opts["jit_maxilp"])), "1 yes / 0 no", 1.0)
    tv("jitfn max-ilp under the launcher's context: ISA == delivered", same("jit_maxilp", "delivered"),
       "ISA identical (1 yes / 0 no)", 1.0)
    tv("max-ilp added to the launcher's context dict: ISA == delivered", same("ctx_plus_maxilp", "delivered"),
       "ISA identical (1 yes / 0 no); the page says 0")
    tv("max-ilp alone in the context (pair dropped): ISA == delivered", same("ctx_maxilp_only", "delivered"),
       "ISA identical (1 yes / 0 no)")
    tv("book pair in the context: ISA == delivered", same("book_pair", "delivered"), "ISA identical (1 yes / 0 no)")
    tv("control: warm-up compile of delivered, ISA == a later compile of delivered", same("warmup", "delivered"),
       "ISA identical (1 yes / 0 no)")
    tv("disk-cache entries added by jit_maxilp after delivered (same effective hints)", added["jit_maxilp"],
       "new cache entries (the page implies 0)", None, unit="count")
    tv("disk-cache entries added by ctx_plus_maxilp after delivered (one more llvm option)", added["ctx_plus_maxilp"],
       "new cache entries", None, unit="count")
    print("masked ISA lines differing from delivered", gaps, flush=True)
    notes.append(f"isa_gap_lines={gaps} opts={opts} cache_added={added} "
                 f"snr={ {n: {o: r.get('snr_db') for o, r in a.items()} for n, a in acc.items()} }")

    # ---- part 2: does keeping the pair matter for time? ---------------------------------------------------------
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(scratch / "cache_timing")
    task = _task(SHAPES)
    for case in task.cases:
        axes = kb._case_axes(case)
        place = {"op": "mla_prefill", "n_q": int(axes["n_q"]), "n_kv": int(axes["n_kv"]), "n_offsets": 2}
        for name, k in kernels.items():
            print(case, name, kb.accuracy(task, k.run, case), flush=True)
        arms = {"delivered dict (post-misched on, lsr-drop, no machine-sink)": kernels["delivered"].run,
                "book pair (post-misched off, lsr-drop)": kernels["book_pair"].run,
                "max-ilp only (pair dropped)": kernels["ctx_maxilp_only"].run}
        control = place["n_q"] == 4632
        if control:
            arms["delivered dict, again"] = kernels["delivered"].run
        t = kb.time_kernels(task, case, arms)
        d, b, m = (t[x] for x in list(arms)[:3])
        orig = place["n_q"] == 4632
        points.append(kb.point(place, b, d, labels=("book pair (post-misched off, lsr-drop)",
                                                    "delivered dict (post-misched on, lsr-drop, no machine-sink)"),
                               claim=None, original=orig, line=184))
        points.append(kb.point(place, b, m, labels=("book pair (post-misched off, lsr-drop)",
                                                    "max-ilp only (pair dropped)"),
                               claim="a", original=orig, line=184))
        if control:
            points.append(kb.point(place, d, t["delivered dict, again"],
                                   labels=("delivered dict", "delivered dict, again"), control=True, line=184))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), default=str)[:4000])
