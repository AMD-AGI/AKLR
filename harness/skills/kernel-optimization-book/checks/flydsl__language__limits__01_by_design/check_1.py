"""flydsl/language/limits.md, section "By design": the compile-level and launch-level facts.
line 51 (E1, E2): "`a * b + c` on f32 vectors compiled to v_pk_mul_f32 + v_pk_add_f32; inside
  `with fx.fastmath("contract"):` it became v_pk_fma_f32. Default fx.exp2 carried 8 v_cndmask + 4 v_ldexp around
  4 v_exp_f32." (E2 also: exp2 fast 4 v_exp_f32 only; exp fast 4 v_exp_f32 + 8 v_cndmask)
line 58 (E3): raw torch.Tensor argument type (?,?):(?{i64},1); through flyc.from_dlpack (100,1000):(1000,1);
  a tensor without a unit-stride axis is rejected; .mark_shape_dynamic(dim, divisibility=...) as the workaround.
line 66 (E4, E23, E26): static block (128,1,1) -> "amdgpu-flat-work-group-size"="128,128"; runtime fx.Int32 block
  -> "1,256"; a runtime block above 256 lanes: hipModuleLaunchKernel failed on stderr, nothing written, the next
  torch op raises; under CUDA-graph capture: 0 graph nodes, nothing written, nothing raises; known_block_size works.
line 73 (no evidence): a second SharedAllocator raises; fields of static=True do not overlap; a @fx.union is one
  allocation sized to its widest variant; LDS of two phases adds up unless declared as a union.
line 82 (E5): flyc.compile[{'waves_per_eu': 2}](f, ...) then a plain recompiling f(...): both LLVM IRs carry
  "amdgpu-waves-per-eu"="2".
Every probe runs in its own fresh process (probes/*.py) with a fresh FlyDSL cache and FLYDSL_DUMP_IR=1; the check
reads the dumped 00_origin.mlir, 21_llvm_ir.ll and 22_final_isa.s. These are compile facts, not timings.
"""
import os, sys, re, glob, json, subprocess, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
PROBES = HERE / "probes"
META = {"order": "flydsl__language__limits__01_by_design", "page": "flydsl/language/limits.md",
        "statements": [51, 58, 66, 73, 82]}
SCRATCH = Path(tempfile.mkdtemp(prefix="kb_bydesign_"))


def probe(script, *args, tag=None):
    tag = tag or "_".join((script,) + args)
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=str(SCRATCH / f"cache_{tag}"), FLYDSL_DUMP_IR="1",
               FLYDSL_DUMP_DIR=str(SCRATCH / f"dump_{tag}"), KBCHECK_NO_TRACER="1")
    with kb.card():   # the card held by this process: no fill-worker measurement runs beside the probe
        p = subprocess.run([sys.executable, str(PROBES / f"{script}.py"), *args], env=env, capture_output=True,
                           text=True, timeout=300)
    out = p.stdout + p.stderr
    result = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
    return {"dump": SCRATCH / f"dump_{tag}", "out": out, "result": result[-1] if result else "", "rc": p.returncode}


def files(dump, pattern):
    return "\n".join(Path(f).read_text() for f in sorted(glob.glob(f"{dump}*/*/{pattern}")))


def count(text, mnemonic):
    return len(re.findall(rf"^\s+{mnemonic}\b", text, re.M))


def v(points, line, place, what, value, claimed=None, original=True):
    points.append(kb.value({"op": "flydsl_compile", "probe": place, "what": what}, [float(value)], what=what,
                           claimed=claimed, unit="count", tolerance_pct=0.0, line=line, original=original))


def run():
    points, notes = [], []
    # ---- line 51: fast-math -------------------------------------------------------------------------------------
    want = {"fma_default": {"v_pk_mul_f32": 2, "v_pk_add_f32": 2, "v_pk_fma_f32": 0},
            "fma_contract": {"v_pk_mul_f32": 0, "v_pk_add_f32": 0, "v_pk_fma_f32": 2},
            "exp2_default": {"v_exp_f32": 4, "v_cndmask_b32": 8, "v_ldexp_f32": 4},
            "exp2_fast": {"v_exp_f32": 4, "v_cndmask_b32": 0, "v_ldexp_f32": 0},
            "exp_fast": {"v_exp_f32": 4, "v_cndmask_b32": 8, "v_ldexp_f32": 0}}
    for mode, counts in want.items():
        r = probe("p_fm", mode)
        isa = files(r["dump"], "*_final_isa.s")
        for mn, claimed in counts.items():
            got = len(re.findall(rf"^\s+{mn}(_e32|_e64)?\b", isa, re.M))
            v(points, 51, f"f32x4 {mode}", f"{mn} count", got, claimed if claimed else None)
            if not claimed:
                notes.append(f"51 {mode}: {mn}={got} (statement: 0)")
    # ---- line 58: raw tensor layout --------------------------------------------------------------------------
    for mode, pattern in (("raw", r"\(\?,\?\):\(\?\{i64\},1\)"), ("dlpack", r"\(100,1000\):\(1000,1\)"),
                          ("dlpack_dyn", r"\(\?\{div=4\},1000\):\(1000,1\)")):
        r = probe("p_lay", mode)
        origin = files(r["dump"], "00_origin.mlir")
        types = sorted(set(re.findall(r"!fly\.memref<f32, global, \([^>]*>", origin)))
        notes.append(f"58 {mode}: 2-D arg {types}")
        v(points, 58, f"100x1000 f32 {mode}", "argument type matches the statement's (1 yes, 0 no)",
          1 if re.search(pattern, origin) else 0, 1)
    r = probe("p_lay", "nounit")
    notes.append(f"58 nounit: {r['result'][:160]}")
    v(points, 58, "100x500 strides (1000,2) raw", "rejected for want of a unit-stride axis (1 yes)",
      1 if ("error" in r["result"] and "stride == 1" in r["result"]) else 0, 1)
    # ---- line 66: block dims ---------------------------------------------------------------------------------
    for mode, lanes, claimed in (("static", "128", "128,128"), ("runtime", "256", "1,256")):
        r = probe("p_blk", mode, lanes)
        ll = files(r["dump"], "*_llvm_ir.ll")
        got = re.findall(r'"amdgpu-flat-work-group-size"="([0-9,]+)"', ll)
        mlir = files(r["dump"], "1[0-9]_*.mlir")
        notes.append(f"66 {mode} {lanes}: flat-work-group-size {got}, reqd_work_group_size in IR "
                     f"{'reqd_work_group_size' in mlir}, {r['result']}")
        v(points, 66, f"{mode} block {lanes}", f'flat-work-group-size == "{claimed}" (1 yes)',
          1 if got == [claimed] else 0, 1)
        v(points, 66, f"{mode} block {lanes}", "rocdl.reqd_work_group_size present (1 yes)",
          1 if "reqd_work_group_size" in mlir else 0, None)
    for mode, lanes, graph in (("runtime", "256", ""), ("runtime", "320", ""), ("runtime", "512", ""),
                               ("runtime", "1024", ""), ("static", "512", ""), ("known", "512", ""),
                               ("runtime", "256", "graph"), ("runtime", "512", "graph"), ("known", "512", "graph")):
        r = probe("p_blk", mode, lanes, *([graph] if graph else []), tag=f"blk_{mode}_{lanes}_{graph}")
        res = json.loads(r["result"][len("RESULT "):]) if r["result"] else {"error": r["out"][-200:]}
        failed_line = "hipModuleLaunchKernel" in r["out"] and "failed" in r["out"]
        notes.append(f"66 {mode} {lanes} {graph or 'eager'}: {res}; stderr launch-failed line {failed_line}")
        pl = f"{mode} block {lanes} {graph or 'eager'}"
        v(points, 66, pl, "slots written", res.get("written", 0), None)
        v(points, 66, pl, "the next torch op raised (1 yes)", 1 if "error" in res else 0, None)
        v(points, 66, pl, "hipModuleLaunchKernel failed line on stderr (1 yes)", 1 if failed_line else 0, None)
        if graph:
            v(points, 66, pl, "graph nodes", res.get("graph_nodes", -1) if isinstance(res.get("graph_nodes"), int)
              else -1, None)
    # ---- line 73: LDS ------------------------------------------------------------------------------------------
    for mode, claimed in (("two_leaves", 49152), ("union", 32768)):
        r = probe("p_lds", mode)
        isa = files(r["dump"], "*_final_isa.s")
        m = re.search(r"\.group_segment_fixed_size:\s+(\d+)", isa)
        notes.append(f"73 {mode}: LDS {m.group(1) if m else None} B, {r['result'][:80]}")
        v(points, 73, f"16 KiB phase A + 32 KiB phase B, {mode}", "group_segment_fixed_size bytes",
          int(m.group(1)) if m else -1, claimed, original=False)
        v(points, 73, f"16 KiB phase A + 32 KiB phase B, {mode}", "output correct (1 yes)",
          1 if "correct=True" in r["result"] else 0, 1, original=False)
    r = probe("p_lds", "two_allocators")
    v(points, 73, "second fx.SharedAllocator in one kernel", "raises (1 yes)",
      1 if "Only one SharedAllocator" in r["result"] else 0, 1, original=False)
    # ---- line 82: sticky hints ---------------------------------------------------------------------------------
    for stage, claimed in (("after", 1), ("fresh", 0)):
        r = probe("p_hint", stage)
        plain = files(str(r["dump"]) + ("_plain" if stage == "after" else ""), "*_llvm_ir.ll")
        if stage == "after":
            plain = "\n".join(Path(f).read_text() for f in glob.glob(f"{r['dump']}_plain/*/*_llvm_ir.ll"))
        got = 1 if '"amdgpu-waves-per-eu"="2"' in plain else 0
        notes.append(f"82 {stage}: plain recompiled IR carries waves-per-eu=2: {got}; {r['result']}")
        v(points, 82, f"plain recompile ({stage} jit object)", 'LLVM IR carries "amdgpu-waves-per-eu"="2" (1 yes)',
          got, claimed if claimed else None, original=(stage == "after"))
    return {"points": points, "finding": " | ".join(notes)}
