"""flydsl/gemm.md, small_m §6 Memory-side knobs, kernarg preload (E12: 2026-11, gfx950, FlyDSL 0.3.2, ISA of the builds).

line 403: "The count is a number of kernel arguments, taken from the first one on; the length the ISA shows is a
number of SGPRs, two per pointer. ... on three pointer arguments a count of 3 gave length 6, as a count of 16 did."
line 408: "Or pass static-layout tensors, `flyc.from_torch_tensor(t, assumed_align=16)`: on five bf16 GEMMs the
preload length was then 6 (2 with dynamic layouts ...); the three operands lowered to bare pointers and the kernarg
segment was 24 B (72 B before)."

Each build runs in its own process (probe_isa.py) with FlyDSL's ISA dump on and an empty cache; the check reads
.amdhsa_user_sgpr_kernarg_preload_length, .amdhsa_kernarg_size and the explicit kernel arguments of the descriptor.
Kernels: the dot2 GEMV of /shared/ab_kernels/p1A (three fx.Tensor arguments; gemv/kernel.py) and p1A's split-K
ring at m=128 (four from_c_void_p pointers; p1A_kernel.py). One timing point (line 401, the reason for the knob):
the GEMV with static layouts and count 16 against the same GEMV with raw tensors and the option unset, and the
control (the same build under two labels)."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__35_small_m_6_memory_side_knobs", "page": "flydsl/gemm.md", "statements": [403, 408]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def probe(*argv):
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "FLYDSL_DEBUG_DUMP_ASM": "1", "FLYDSL_DUMP_DIR": d, "FLYDSL_RUNTIME_CACHE_DIR": d + "/c"}
        out = subprocess.run([sys.executable, str(HERE / "probe_isa.py"), *map(str, argv)], env=env,
                             capture_output=True, text=True, timeout=600)
        line = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
        if not line:
            raise RuntimeError(f"probe {argv} failed:\n{out.stdout[-2000:]}\n{out.stderr[-4000:]}")
        return json.loads(line[0][6:])


def run():
    points, notes = [], []
    # (kernel, m, n, k, count, form, claimed length, claimed kernarg size, line)
    builds = [
        ("gemv", 1, 896, 7168, 0, "dyn", None, None, 408),
        ("gemv", 1, 896, 7168, 16, "dyn", 2, 72, 408),
        ("gemv", 1, 896, 7168, 0, "static", None, None, 408),
        ("gemv", 1, 896, 7168, 1, "static", 2, None, 403),
        ("gemv", 1, 896, 7168, 2, "static", 4, None, 403),
        ("gemv", 1, 896, 7168, 3, "static", 6, 24, 403),
        ("gemv", 1, 896, 7168, 16, "static", 6, 24, 408),
        ("gemv", 2, 7168, 512, 16, "dyn", 2, 72, 408),
        ("gemv", 2, 7168, 512, 16, "static", 6, 24, 408),
        ("gemv", 2, 7168, 512, 3, "dyn", None, None, 403),
        ("p1a", 128, 896, 7168, 1, "ptr", 2, None, 403),
        ("p1a", 128, 896, 7168, 3, "ptr", 6, None, 403),
        ("p1a", 128, 896, 7168, 16, "ptr", 8, None, 403),
    ]
    for which, m, n, k, count, form, length, size, line in builds:
        argv = [which, m, n, k, count] + ([form] if which == "gemv" else [])
        r = probe(*argv)
        kern = r["kernels"][0]
        explicit = [a for a in kern["args"] if not a.startswith("hidden")]
        place = {"op": "gemm", "m": m, "n": n, "k": k, "kernel": "dot2 GEMV" if which == "gemv" else "split-K ring (p1A)",
                 "args": {"dyn": "raw torch tensors (dynamic layout)", "static": "from_torch_tensor(assumed_align=16)",
                          "ptr": "from_c_void_p pointers"}[form], "preload_count": count}
        orig = which == "gemv" and form != "dyn" and count in (3, 16)
        points.append(kb.value(place, [kern["preload_length"]], what="kernarg preload length (SGPRs)",
                               claimed=length, unit="sgpr", line=line, original=orig, explicit_args=explicit,
                               max_abs_err=r["max_abs_err"]))
        points.append(kb.value(place, [kern["kernarg_size"]], what="kernarg segment size (bytes)",
                               claimed=size, unit="bytes", line=line, original=orig, explicit_args=explicit))
        notes.append(f"{which} m{m} n{n} k{k} count{count} {form}: len {kern['preload_length']} size {kern['kernarg_size']} args {explicit}")

    # timing: static layouts + preload 16 against raw tensors with the option unset, GEMV at n896 k7168
    spec_dir = HERE / "gemv"
    mod = kb.load_dir(spec_dir)
    pre = lambda **c: mod.launch(c["a"], c["b"], c["out"], preload=16, form="static")
    plain = lambda **c: mod.launch(c["a"], c["b"], c["out"], preload=0, form="dyn")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 896, "k": 7168}, workloads=[{"m": 1}, {"m": 2}]))
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        for label, fn in (("pre", pre), ("plain", plain)):
            acc = kb.accuracy(task, fn, case)
            snr = min(v.get("snr_db", -1) for v in acc.values())
            notes.append(f"{case} {label} snr {snr:.1f} dB")
            assert snr > 30, (case, label, acc)
        t = kb.time_kernels(task, case, {"pre": pre, "pre_again": pre, "plain": plain})
        place = {"op": "gemm", "n": 896, "k": 7168, "m": m, "kernel": "dot2 GEMV"}
        points.append(kb.point(place, t["pre"], t["plain"], line=401, claim="a",
                               labels=("static layouts, kernarg preload 16", "raw tensors, no preload option")))
        points.append(kb.point(place, t["pre"], t["pre_again"], line=401, control=True,
                               labels=("static layouts, kernarg preload 16", "same build, second label")))
    return {"points": points, "notes": notes,
            "finding": "preload length = 2 SGPRs per preloaded pointer argument, counted from the first argument; "
                       "raw tensors preload only the first pointer (length 2, 72 B kernarg), static layouts give "
                       "three bare 8 B pointers, length 6, 24 B"}
