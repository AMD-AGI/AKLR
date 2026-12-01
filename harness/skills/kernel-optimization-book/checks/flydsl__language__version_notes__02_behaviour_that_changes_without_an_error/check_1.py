"""flydsl/language/version_notes.md, "Behaviour that changes without an error" (lines 57, 64, 70, 74, 81).

57: on 0.3.2 a bare `passthrough` key in `value_attrs` is dropped at convert-gpu-to-rocdl and `llvm.passthrough`
    reaches the LLVM function (E4); on 0.2.4 the reverse (E5); the denormal attribute reaches the IR but not the
    mode register.
64: `waves_per_eu`: 0.3.0 wrote an exact "N,N" bound (vectorAdd .amdhsa_next_free_vgpr 16 -> 169 at N=2, E12);
    0.3.1+ set `rocdl.waves_per_eu`, a lower bound only, the 0.3.2 IR carries "amdgpu-waves-per-eu"="2" (E6).
70: from 0.3.1 static block dims set known_block_size: "128,128" for block (128,1,1), "1,256" for a runtime
    block (E7); not checked by FlyDSL; HIP rejects a larger runtime block at launch and the kernel does not run.
74: 0.3.2 lowers afn f32 math.exp2 to rocdl.exp2: fx.exp2(x, fastmath="fast") is a bare v_exp_f32 (E8).
81: from 0.3.1 flyc.compile under COMPILE_ONLY returns None (E9).

Only FlyDSL 0.5.0 is installed here: every probe is of 0.5.0 (the 0.3.2 claims are read as "0.3.2 and later");
0.2.4, 0.3.0 and 0.3.1 cannot be probed. The compile probes run probe.py in fresh processes (the dump and
COMPILE_ONLY switches are read at import) and read the dumped LLVM IR and ISA. The timing part measures what
the 64 statement's two waves_per_eu forms cost on the vectorAdd: the int form (lower bound, what 0.3.1+ writes
for N) against the (N, N) tuple (the exact bound 0.3.0 wrote, still reachable on 0.5.0).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__language__version_notes__02_behaviour_that_changes_without_an_error",
        "page": "flydsl/language/version_notes.md", "statements": [57, 64, 70, 74, 81]}
HERE = Path(__file__).resolve().parent
CLOCK_TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PASS = [["amdgpu-agpr-alloc", "0"], ["denormal-fp-math-f32", "preserve-sign,preserve-sign"]]


def probe(variant: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("COMPILE_ONLY", "FLYDSL_DUMP_IR", "FLYDSL_DUMP_DIR")}
    out = subprocess.run([sys.executable, str(HERE / "probe.py"), json.dumps(variant)], capture_output=True,
                         text=True, env=env, timeout=600)
    for line in out.stdout.splitlines():
        if line.startswith("PROBE_JSON "):
            return json.loads(line[len("PROBE_JSON "):])
    raise RuntimeError(f"probe {variant} printed no result: {out.stderr[-1500:]}")


def attrs(d: dict) -> dict:
    return dict(d.get("llvm_attrs") or [])


def run():
    kb.take_gpu()
    pts = []
    P = lambda **kw: {"op": "flydsl_compile", "flydsl": "0.5.0", "kernel": "vectorAdd", **kw}
    V = lambda place, x, what, claimed=None, line=None, **kw: pts.append(
        kb.value(place, [float(x)], what=what, claimed=claimed, unit="count", tolerance_pct=0.0, line=line, **kw))

    # ---- 57: passthrough spellings -------------------------------------------------------------------------
    bare = probe({"attrs": {"passthrough": PASS}})
    llvm = probe({"attrs": {"llvm.passthrough": PASS}})
    for name, d in (("passthrough", bare), ("llvm.passthrough", llvm)):
        a = attrs(d)
        reached = sum(k in a for k in ("amdgpu-agpr-alloc", "denormal-fp-math-f32"))
        V(P(value_attrs_key=name), reached, "of the 2 value_attrs entries, how many reach the LLVM IR",
          claimed=2 if name == "llvm.passthrough" else None, line=57, original=True, statement_says=
          "2" if name == "llvm.passthrough" else "0 (dropped at convert-gpu-to-rocdl)")
        last = max([int(k[:2]) for k, v in d["passthrough_in_stage"].items() if v[0]] or [-1])
        V(P(value_attrs_key=name), last, "last dumped stage whose MLIR still holds a passthrough attribute "
          "(11 = convert-gpu-to-rocdl; -1 none)", line=57, original=True)
    V(P(value_attrs_key="llvm.passthrough", attr="denormal-fp-math-f32=preserve-sign"), llvm["denorm_mode_32"],
      ".amdhsa_float_denorm_mode_32 in the ISA (3 = denormals kept, 0 = flushed)", claimed=3, line=57,
      statement_says="attribute reaches the IR but not the mode register")

    # ---- 64: waves_per_eu ----------------------------------------------------------------------------------
    for label, hint in (("none", None), ("int 2", 2), ("tuple (2,2)", [2, 2]), ("int 4", 4), ("tuple (4,4)", [4, 4])):
        d = probe({"hints": {"waves_per_eu": hint}} if hint is not None else {})
        a = attrs(d)
        place = P(waves_per_eu=label)
        V(place, d["next_free_vgpr"], ".amdhsa_next_free_vgpr", line=64, original=label == "int 2",
          claimed=16 if label in ("none", "int 2") else (169 if label == "tuple (2,2)" else None),
          ir_attr=a.get("amdgpu-waves-per-eu"))
        if label == "int 2":
            V(place, 1.0 if a.get("amdgpu-waves-per-eu") == "2" else 0.0,
              'LLVM IR carries "amdgpu-waves-per-eu"="2" (1 = yes)', claimed=1, line=64, original=True)
    again = probe({"hints": {"waves_per_eu": [2, 2]}})
    V(P(waves_per_eu="tuple (2,2)", repeat="second process"), again["next_free_vgpr"],
      ".amdhsa_next_free_vgpr, same variant compiled in a second process (control)", claimed=169, line=64,
      control=True)

    # ---- 70: block size ------------------------------------------------------------------------------------
    for label, claimed in (("static (128,1,1)", "128,128"), ("runtime Int32", "1,256"), ("static (512,1,1)", None)):
        d = probe({"block": {"static (128,1,1)": "static128", "runtime Int32": "runtime",
                             "static (512,1,1)": "static512"}[label]})
        fw = attrs(d).get("amdgpu-flat-work-group-size", "")
        lo, _, hi = fw.partition(",")
        for part, val, want in (("min", lo, claimed and claimed.split(",")[0]), ("max", hi, claimed and claimed.split(",")[1])):
            V(P(block=label), float(val or -1), f'"amdgpu-flat-work-group-size" {part}', line=70,
              claimed=float(want) if want else None, original=label != "static (512,1,1)",
              compile_error=d.get("error"))
    for bs in (256, 512):
        d = probe({"block": "runtime", "launch_bs": bs})
        place = P(block="runtime Int32", launch_block=bs)
        V(place, 1.0 if d["launch_error"] is None else 0.0, "FlyDSL launch call returned without raising (1 = yes)",
          claimed=1, line=70, raised=d.get("launch_error"))
        V(place, 1.0 if d.get("c_written_fraction") == 1.0 else 0.0, "kernel ran and C == A + B (1 = yes)",
          claimed=1 if bs == 256 else None, line=70, statement_says="does not run" if bs > 256 else "runs",
          after_error=d.get("check_error"))

    # ---- 74: fast exp2 -------------------------------------------------------------------------------------
    for label in ("exp2_fast", "exp2_default"):
        d = probe({"body": label})
        place = P(body=label.replace("_", ' fastmath=') if label == "exp2_fast" else "exp2 default", lanes=4)
        V(place, d["v_exp_f32"], "v_exp_f32 in the ISA (4 lanes of f32 per thread)", claimed=4, line=74,
          original=label == "exp2_fast", ll_calls=d.get("ll_exp2_calls"))
        V(place, d["v_cndmask"] + d["v_ldexp"], "v_cndmask + v_ldexp in the ISA (range scaling)", line=74,
          original=label == "exp2_fast", statement_says="0 for fast" if label == "exp2_fast" else "")

    # ---- 81: COMPILE_ONLY ----------------------------------------------------------------------------------
    for co in (True, False):
        d = probe({"compile_only": co})
        V(P(compile_only=co), 1.0 if d["returned"] is None else 0.0, "flyc.compile returned None (1 = yes)",
          claimed=1 if co else None, line=81, original=co, returned=d["returned"])

    # ---- 64, consequence: time of the two waves_per_eu spellings ------------------------------------------
    import torch
    sys.path.insert(0, str(HERE))
    import vadd
    task = kb.Task(kb.schema_text(CLOCK_TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # its clock only
    variants = {"waves_per_eu int 2 (lower bound)": ("i2", {"waves_per_eu": 2}),
                "waves_per_eu tuple (2,2) (exact)": ("t2", {"waves_per_eu": (2, 2)}),
                "no waves_per_eu": ("no", None)}
    for m, n in ((1024, 1024), (4096, 4096), (8192, 16384)):
        A = torch.randn(m, n, device="cuda"); B = torch.randn(m, n, device="cuda")
        C = torch.zeros(m, n, device="cuda")   # one output for every arm: placement differs between tensors
        fns = {}
        for lab, (tag, hints) in variants.items():
            comp, launch = vadd.make(f"{tag}_{m}_{n}", hints)
            C.zero_()
            f = comp(launch, A, B, C)
            torch.cuda.synchronize()
            assert torch.equal(C, A + B), f"{lab} wrong at {m}x{n}"
            C.zero_()
            f(A, B, C, torch.cuda.current_stream())
            torch.cuda.synchronize()
            assert torch.equal(C, A + B), f"{lab} wrong at {m}x{n} (compiled call)"
            fns[lab] = (lambda f=f: f(A, B, C, torch.cuda.current_stream()))
        arms = {**fns, "no waves_per_eu (control copy)": fns["no waves_per_eu"]}
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "elementwise_add_f32", "kernel": "vectorAdd", "m": m, "n": n, "mib_per_tensor": m * n * 4 >> 20}
        i2, t2, no = ("waves_per_eu int 2 (lower bound)", "waves_per_eu tuple (2,2) (exact)", "no waves_per_eu")
        pts.append(kb.point(place, t[no], t[i2], labels=(no, i2), claim="tie", line=64))
        pts.append(kb.point(place, t[i2], t[t2], labels=(i2, t2), claim=None, line=64))
        pts.append(kb.point(place, t[no], t["no waves_per_eu (control copy)"],
                            labels=(no, "no waves_per_eu (control copy)"), control=True, line=64))
        del A, B, C
    return {"points": pts, "finding": "On FlyDSL 0.5.0 the 0.3.2 behaviours of lines 57/64/70/74/81 all reproduce "
            "in the compiled IR/ISA; see the points for the waves_per_eu tuple's VGPR and time cost."}
