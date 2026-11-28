"""flydsl/language/limits.md, section "Unclassified": the compiler-behaviour statements of lines 88, 92, 94, 100,
103, 114, 120, 126, 134, 138, 141 (evidence E2, E6-E12, E14, E16, E18-E20, E25). Each is a fact about what FlyDSL
emits or does, not a speed: the readings are counts read from FlyDSL's own dumps (FLYDSL_DUMP_IR=1: the MLIR
stages, NN_llvm_ir.ll, NN_final_isa.s with its code-object metadata) and, where the statement is about the GPU,
outcomes of launches (stale words in 200 launches, words written, whether the next torch call raises).

Probe kernels: kern.py (one variant each, see its docstring); probe.py compiles one variant in a fresh process
(compile-only, COMPILE_ONLY=1 ARCH=gfx950, CPU tensors, no GPU, unless 'gpu') and prints what the dumps hold;
arch_probe.py prints what get_rocm_arch() and fx.rocdl.s_waitcnt saw. Every probe runs in its own process with the
JIT cache off (except the cache steps of line 120, which use a private cache directory).

Line 88   bare `passthrough` vs `llvm.passthrough` in value_attrs: probe key count in LLVM IR, stage it vanishes.
Line 92   rocdl.waves_per_eu 3 by walking ctx.gpu_module_body before / after .launch(), value_attrs, compile_hints.
Line 94   VALU kernel with ~64 (and ~128) live f32: maxnreg hint, llvm.passthrough amdgpu-num-vgpr N, waves_per_eu.
Line 100  FLYDSL_COMPILE_OPT_LEVEL 0 vs 3: ISA and LLVM IR hashes, two kernels.
Line 103  FLYDSL_DEBUG_DUMP_ASM=1 without FLYDSL_DUMP_IR: files written.
Line 114  one 16-byte LDS load, fx.ptr_load / llvm.LoadOp, alignment 4/8/16, offset tid*16 or + a runtime argument.
Line 120  static SharedAllocator of 163840 / 180224 / 196608 B: compile-only (exit, error text, cache), GPU launches.
Line 126  get_rocm_arch() and s_waitcnt with ARCH=gfx950 and no rocm_agent_enumerator on PATH; ARCH=gfx1201 on this host.
Line 134  fx.exp2 / exp / log2 / sqrt / rsqrt / sin on 4 f32 lanes, default and fastmath="fast": ISA instruction counts.
Line 138  llvm.passthrough denormal-fp-math-f32 preserve-sign: .amdhsa_float_denorm_mode_32, and 2 * 1e-39 on the GPU.
Line 141  wave 0 barrier;barrier / wave 1 barrier;ds_write;barrier: gpu.barrier per stage, s_barrier, stale launches.
Control: one variant compiled in two processes gives the same ISA hash.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__language__limits__02_unclassified", "page": "flydsl/language/limits.md",
        "statements": [88, 92, 94, 100, 103, 114, 120, 126, 134, 138, 141]}
HERE = Path(__file__).resolve().parent
PY = sys.executable
TMP = Path(tempfile.mkdtemp(prefix="kbc_limits02_"))
BASE_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("FLYDSL_", "COMPILE_ONLY", "ARCH", "REGS"))}
COMPILE = {"COMPILE_ONLY": "1", "ARCH": "gfx950", "FLYDSL_DUMP_IR": "1", "FLYDSL_RUNTIME_ENABLE_CACHE": "0"}


def _run(args, env, timeout=600):
    p = subprocess.run([PY, *map(str, args)], env={**BASE_ENV, **env}, capture_output=True, text=True,
                       timeout=timeout, cwd=str(TMP))
    return p.returncode, p.stdout, p.stderr


def probe(variant, extra=None, gpu=False, flags=None):
    dump = Path(tempfile.mkdtemp(dir=TMP))
    env = dict(COMPILE if flags is None else flags)
    if gpu:
        env.pop("COMPILE_ONLY", None)
        env.pop("ARCH", None)
    env.update(extra or {})
    code, out, err = _run([HERE / "probe.py", variant, dump] + (["gpu"] if gpu else []), env)
    lines = [l for l in out.splitlines() if l.startswith("PROBE ")]
    assert lines, f"{variant}: exit {code}\n{err[-2000:]}"
    d = json.loads(lines[-1][6:])
    d["exit"] = code
    d["stderr_errors"] = [l for l in err.splitlines() if "exceeds limit" in l or "hipModuleLaunchKernel" in l]
    d["walk_found"] = [int(x) for x in re.findall(r"WALK_FOUND (\d+)", out)]
    shutil.rmtree(dump, ignore_errors=True)
    return d


def ops(d, *names):
    return sum(v for k, v in d.get("ops", {}).items() if any(k.startswith(n) for n in names))


def V(points, line, place, x, what, claimed=None, unit="count", **kw):
    if claimed == 0:  # kbcheck reads a claim of 0 as no claim: state it as "is 0", 1 for yes
        kw["count"] = x
        x, what, claimed = int(x == 0), f"{what} is 0 (1 yes, 0 no)", 1
    points.append(kb.value({"op": "flydsl_compile", **place}, [float(x)], what=what, claimed=claimed, unit=unit,
                           line=line, **kw))


def run():
    pts, notes = [], []

    # ---- line 88: bare passthrough --------------------------------------------------------------------------
    for key, var, want in (("passthrough", "attr_bare", 0), ("llvm.passthrough", "attr_llvm", 1)):
        d = probe(var)
        V(pts, 88, {"probe": "value_attrs key", "key": key}, d["ll_probe_attr"],
          "probe attribute in the LLVM IR function attributes", claimed=want, original=True)
        st = d["stages"]
        last = max((k for k, v in st.items() if v["probe"]), default="none")
        V(pts, 88, {"probe": "value_attrs key, last MLIR stage holding it", "key": key},
          int(last[:2]) if last != "none" else -1, "number of the last dumped MLIR stage holding the attribute")
        notes.append(f"88 {key}: in LLVM IR {d['ll_probe_attr']}, last MLIR stage {last}")

    # ---- line 92: gpu_module_body walk ----------------------------------------------------------------------
    for how, var, want in (("walk before .launch()", "wpe_walk_before", 0), ("walk after .launch()", "wpe_walk_after", 1),
                           ("value_attrs rocdl.waves_per_eu", "wpe_value_attrs", 1),
                           ("compile_hints waves_per_eu", "wpe_hint", 1)):
        d = probe(var)
        V(pts, 92, {"probe": "waves_per_eu 3", "how": how}, len([w for w in d["ll_wpe"] if w.startswith("3")]),
          'functions with "amdgpu-waves-per-eu"="3" in the LLVM IR', claimed=want, original=True)
        if d["walk_found"]:
            V(pts, 92, {"probe": "waves_per_eu 3, gpu.func ops the walk found", "how": how}, d["walk_found"][0],
              "gpu.func ops found by the walk", claimed=want, original=True)
        notes.append(f"92 {how}: wpe={d['ll_wpe']} walk={d['walk_found']}")

    # ---- line 94: register cap ------------------------------------------------------------------------------
    for regs, variants in ((64, ["regs_none", "regs_maxnreg32", "regs_cap32", "regs_cap36", "regs_cap40", "regs_cap48",
                                 "regs_wpe8"]),
                           (128, ["regs_none", "regs_cap48", "regs_cap64", "regs_cap96", "regs_wpe4", "regs_wpe8"])):
        for var in variants:
            d = probe(var, {"REGS": str(regs)})
            how = var[5:]
            place = {"probe": "register cap on a VALU kernel", "live_f32": regs, "how": how}
            if not d["compiled"]:
                V(pts, 94, place, 0, "compiled (1) or raised (0)", claimed=1, original=(how == "maxnreg32"),
                  error=d.get("error", "")[:200])
                notes.append(f"94 regs{regs} {how}: raised {d.get('error','')[:90]}")
                continue
            V(pts, 94, place, d["vgpr_count"], "arch VGPRs (.vgpr_count)", original=(regs == 64))
            V(pts, 94, place, d["vgpr_spill_count"], "VGPR spills (.vgpr_spill_count)", original=(regs == 64))
            notes.append(f"94 regs{regs} {how}: vgpr {d['vgpr_count']} spill {d['vgpr_spill_count']} "
                         f"agpr {d['agpr_count']} scratch {d['private_segment_fixed_size']}")

    # ---- line 100: opt level; control ---------------------------------------------------------------------------
    for var in ("regs_none", "math_exp2_default"):
        h = {lvl: probe(var, {"FLYDSL_COMPILE_OPT_LEVEL": lvl}) for lvl in ("0", "3")}
        V(pts, 100, {"probe": "FLYDSL_COMPILE_OPT_LEVEL 0 vs 3", "kernel": var},
          int(h["0"]["isa_sha"] == h["3"]["isa_sha"] and h["0"]["ll_sha"] == h["3"]["ll_sha"]),
          "final ISA and LLVM IR byte-identical (1) or not (0)", claimed=1, original=True)
        if var == "regs_none":
            again = probe(var, {"FLYDSL_COMPILE_OPT_LEVEL": "0"})
            V(pts, 100, {"probe": "control: same variant, same flags, two processes", "kernel": var},
              int(again["isa_sha"] == h["0"]["isa_sha"]), "final ISA identical (1)", claimed=1, control=True)

    # ---- line 103: DUMP_ASM ---------------------------------------------------------------------------------------
    d = probe("regs_none", flags={"COMPILE_ONLY": "1", "ARCH": "gfx950", "FLYDSL_DEBUG_DUMP_ASM": "1",
                                  "FLYDSL_RUNTIME_ENABLE_CACHE": "0"})
    V(pts, 103, {"probe": "FLYDSL_DEBUG_DUMP_ASM=1 without FLYDSL_DUMP_IR"}, len(d["files"]),
      "files written to FLYDSL_DUMP_DIR", claimed=0, original=True)
    V(pts, 103, {"probe": "FLYDSL_DEBUG_DUMP_ASM=1 without FLYDSL_DUMP_IR, final ISA files"},
      len([f for f in d["files"] if f.endswith("final_isa.s")]), "NN_final_isa.s files written", claimed=0)
    notes.append(f"103 files {d['files']}")

    # ---- line 114: LDS load alignment -----------------------------------------------------------------------------
    for form in ("ptr", "llvm"):
        for off in ("r", "c"):
            for al in (4, 8, 16):
                d = probe(f"lds_{form}_{off}_a{al}")
                place = {"probe": "16-byte LDS load", "form": {"ptr": "fx.ptr_load via PointerType align",
                                                               "llvm": "llvm.LoadOp alignment"}[form],
                         "offset": {"r": "tid*16 + runtime byte argument", "c": "tid*16"}[off], "alignment": al}
                orig = (off == "r")
                V(pts, 114, place, ops(d, "ds_read_b128"), "ds_read_b128", original=orig,
                  claimed=(1 if al == 16 or off == "c" else 0))
                V(pts, 114, place, ops(d, "ds_read2_b32"), "ds_read2_b32", original=orig,
                  claimed=(2 if (al == 4 and off == "r") else 0))
                V(pts, 114, place, ops(d, "ds_read2_b64"), "ds_read2_b64", original=orig,
                  claimed=(1 if (al == 8 and off == "r") else 0))
                notes.append(f"114 {form} {off} a{al}: " + str({k: v for k, v in d['ops'].items() if k.startswith('ds_read')}))

    # ---- line 134: fast math ---------------------------------------------------------------------------------------
    for fn in ("exp2", "exp", "log2", "sqrt", "rsqrt", "sin"):
        for mode in ("default", "fast"):
            d = probe(f"math_{fn}_{mode}")
            n_all = sum(d["ops"].values())
            place = {"probe": "f32 math on 4 lanes", "fn": fn, "fastmath": mode}
            orig = fn in ("exp2", "exp")
            V(pts, 134, place, ops(d, "v_cndmask"), "v_cndmask_b32", original=orig,
              claimed=(0 if (fn == "exp2" and mode == "fast") else 8 if orig else None))
            V(pts, 134, place, n_all, "instructions in the kernel (whole ISA; the bare copy kernel has 12)")
            notes.append(f"134 {fn} {mode}: {n_all} instr, " + str({k: v for k, v in d['ops'].items() if k.startswith(('v_exp', 'v_log', 'v_sqrt', 'v_rsq', 'v_sin', 'v_cndmask', 'v_ldexp'))}))

    # ---- line 138: denormals (compile) ------------------------------------------------------------------------------
    den = {}
    for var in ("denorm_none", "denorm_pt"):
        den[var] = d = probe(var)
        how = {"denorm_none": "no attribute", "denorm_pt": "llvm.passthrough denormal-fp-math-f32 preserve-sign"}[var]
        V(pts, 138, {"probe": "f32 denormal mode", "how": how}, len(d["ll_denorm"]),
          "denormal-fp-math-f32 in the LLVM IR", claimed=(1 if var == "denorm_pt" else 0), original=True)
        V(pts, 138, {"probe": "f32 denormal mode", "how": how}, d["float_denorm_mode_32"],
          ".amdhsa_float_denorm_mode_32", claimed=3, original=True)

    # ---- line 141: barrier merge (compile) -------------------------------------------------------------------------
    for var in ("bar_merge", "bar_asm"):
        d = probe(var)
        st = d["stages"]
        how = {"bar_merge": "wave 0 barrier;barrier", "bar_asm": "wave 0 barrier;asm;barrier"}[var]
        pre = [v["gpu_barrier"] for k, v in sorted(st.items()) if k.startswith("05_")][0]
        post = [v["gpu_barrier"] for k, v in sorted(st.items()) if k.startswith("06_")][0]
        V(pts, 141, {"probe": "wave-role barriers", "how": how, "stage": "05 before first canonicalize"}, pre,
          "gpu.barrier ops", claimed=4, original=True)
        V(pts, 141, {"probe": "wave-role barriers", "how": how, "stage": "06 after first canonicalize"}, post,
          "gpu.barrier ops", claimed=(3 if var == "bar_merge" else 4), original=True)
        V(pts, 141, {"probe": "wave-role barriers", "how": how, "stage": "final ISA"}, ops(d, "s_barrier"),
          "s_barrier", claimed=(3 if var == "bar_merge" else 4), original=True)

    # ---- line 120: LDS overflow (compile-only, private cache) -----------------------------------------------------
    cache = Path(tempfile.mkdtemp(dir=TMP))
    flags = {"COMPILE_ONLY": "1", "ARCH": "gfx950", "FLYDSL_RUNTIME_CACHE_DIR": str(cache)}
    for step in ("fresh", "cached"):
        d = probe("ldsbytes196608", flags=flags)
        place = {"probe": "static SharedAllocator 196608 B, compile-only", "step": step}
        V(pts, 120, place, d["exit"], "process exit code", claimed=0, original=True)
        V(pts, 120, place, len([l for l in d["stderr_errors"] if "exceeds limit" in l]),
          "'local memory ... exceeds limit' lines on stderr", claimed=(1 if step == "fresh" else 0), original=True)
    n_cached = sum(1 for _ in cache.rglob("*") if _.is_file())
    V(pts, 120, {"probe": "static SharedAllocator 196608 B, compile-only", "step": "cache files after"}, n_cached,
      "files in the JIT cache directory")
    d = probe("ldsbytes196608")
    V(pts, 120, {"probe": "static SharedAllocator 196608 B, compile-only", "step": "dump"},
      d["group_segment_fixed_size"], ".group_segment_fixed_size", claimed=196608, original=True)

    # ---- line 126: arch helpers ----------------------------------------------------------------------------------
    def arch(env, strip):
        dump = Path(tempfile.mkdtemp(dir=TMP))
        e = {"COMPILE_ONLY": "1", "FLYDSL_DUMP_IR": "1", "FLYDSL_RUNTIME_ENABLE_CACHE": "0", **env}
        if strip:
            e["PATH"] = "/usr/bin:/bin"
        code, out, err = _run([HERE / "arch_probe.py", dump], e)
        lines = [l for l in out.splitlines() if l.startswith("ARCH ")]
        assert lines, err[-1500:]
        return json.loads(lines[-1][5:])

    for env, strip, label in (({"ARCH": "gfx950"}, True, "ARCH=gfx950, no rocm_agent_enumerator"),
                              ({"ARCH": "gfx950", "FLYDSL_GPU_ARCH": "gfx950"}, True,
                               "ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950, no rocm_agent_enumerator"),
                              ({"ARCH": "gfx950"}, False, "ARCH=gfx950, MI355X host"),
                              ({"ARCH": "gfx1201"}, False, "ARCH=gfx1201, MI355X host"),
                              ({"ARCH": "gfx1201", "FLYDSL_GPU_ARCH": "gfx1201"}, False,
                               "ARCH=gfx1201 FLYDSL_GPU_ARCH=gfx1201, MI355X host")):
        a = arch(env, strip)
        tgt = env["ARCH"]
        place = {"probe": "arch-dispatched helpers", "env": label}
        V(pts, 126, place, int(a["get_rocm_arch"] == tgt), "get_rocm_arch() equals ARCH (1) or not (0)",
          claimed=(0 if label.startswith("ARCH=gfx950, no") else None), original=label.startswith("ARCH=gfx950, no"),
          seen=a["get_rocm_arch"])
        ok = int(any(re.fullmatch(r"s_waitcnt vmcnt\(0\) lgkmcnt\(0\)", l) for l in a.get("waitcnt_lines", [])))
        V(pts, 126, place, ok, "s_waitcnt(vmcnt=0, lgkmcnt=0) compiled to 'vmcnt(0) lgkmcnt(0)' (1) or not (0)",
          waits=a.get("waitcnt_lines"))
        notes.append(f"126 {label}: {a}")

    # ---- GPU parts: lines 120, 138, 141 ---------------------------------------------------------------------------
    kb.take_gpu()
    gcache = Path(tempfile.mkdtemp(dir=TMP))
    gflags = {"FLYDSL_RUNTIME_CACHE_DIR": str(gcache)}
    for nbytes, step in ((196608, "fresh"), (196608, "cached"), (180224, "fresh"), (163840, "fresh")):
        d = probe(f"ldsbytes{nbytes}", gpu=True, flags=gflags)
        place = {"probe": "static SharedAllocator LDS, GPU launch", "lds_bytes": nbytes, "step": step}
        V(pts, 120, place, d.get("written") or 0, "of 64 words written", claimed=(64 if nbytes <= 163840 else 0),
          original=True)
        V(pts, 120, place, int(d.get("first_call_error") is not None or d["exit"] != 0),
          "the FlyDSL call or the synchronize after it raised (1) or not (0)", claimed=0, original=True)
        V(pts, 120, place, len([l for l in d["stderr_errors"] if "hipModuleLaunchKernel" in l]),
          "'hipModuleLaunchKernel(...) failed' lines on stderr", claimed=(0 if nbytes <= 163840 else 1),
          original=True)
        V(pts, 120, place, int(d.get("next_torch_kernel_error") is not None),
          "the next torch kernel launch raised (1) or not (0)")
        notes.append(f"120 gpu {nbytes} {step}: written {d.get('written')} first_err {d.get('first_call_error')} "
                     f"next_torch {str(d.get('next_torch_kernel_error'))[:70]}")
    for var in ("denorm_none", "denorm_pt"):
        d = probe(var, gpu=True)
        how = {"denorm_none": "no attribute", "denorm_pt": "llvm.passthrough denormal-fp-math-f32 preserve-sign"}[var]
        V(pts, 138, {"probe": "f32 denormal mode, GPU: 2 * 1e-39", "how": how}, d["denormal_out_nonzero"],
          "of 256 outputs nonzero (denormal kept)", claimed=256, original=True)
    for var in ("bar_merge", "bar_asm", "bar_uniform"):
        d = probe(var, gpu=True)
        how = {"bar_merge": "wave 0 barrier;barrier", "bar_asm": "wave 0 barrier;asm;barrier",
               "bar_uniform": "both waves barrier;ds_write;barrier"}[var]
        V(pts, 141, {"probe": "wave-role barriers, GPU", "how": how, "launches": d["launches"]},
          d["stale_launches"], "launches in which a wave read a stale LDS word",
          claimed=(d["launches"] if var == "bar_merge" else 0), original=(var != "bar_uniform"))
        notes.append(f"141 gpu {how}: stale {d['stale_launches']}/{d['launches']} s_barrier {ops(d, 's_barrier')}")

    shutil.rmtree(TMP, ignore_errors=True)
    return {"points": pts, "finding": " | ".join(notes)}
