"""flydsl/gemm.md, mainloop §4 Register plan and inline-asm constraints, line 164 (E11):

"Put them under "llvm.passthrough": [...]. A bare "passthrough": [...] key is silently dropped at
convert_gpu_to_rocdl. Pass them in the kernel call, my_kernel(..., value_attrs=...), which attaches them to the
gpu.func, not in .launch(value_attrs=...), which attaches them to the launch op: there an amdgpu-agpr-alloc was
dropped, and in the kernel call it took effect. A dropped attribute gives no error."

E11: [2026-11, gfx950, FlyDSL 0.3.2, N=1, ISA of the builds] launch value_attrs: dropped; kernel call: took effect
(accum_offset 64, 296 B scratch, 726 v_accvgpr) (bf16 GEMM N=6144, K=1536, m=4096 256x384 tile).

The check builds the delivered bf16 GEMM gemm_n6144_k1536 (d98f240e6ff6c6bb, whose m=4096 config is the 256x384
tile, 512 threads) with one knob added (gemm_attrs/kernel.py: ATTR_WHERE kernel|launch, ATTR_KEY, ATTR_ENTRIES),
compiles each variant once with FLYDSL_DUMP_IR=1 into its own folder, and reads back from the LLVM IR whether the
attribute reached the function and from the final ISA accum_offset, agpr_count, scratch, v_accvgpr count. Same at
m=1024 (128x192 tile, 256 threads), and for a second attribute (amdgpu-waves-per-eu). Then it times the
agpr-alloc build that took effect against the default build at m=4096 (with a control), dump off.
"""
import glob
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "flydsl__gemm__11_mainloop_4_register_plan_and_inline_asm_", "page": "flydsl/gemm.md",
        "statements": [164]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k1536/d98f240e6ff6c6bb.json"
LINE = 164


def _isa_facts(mod, m, attr, attr_name):
    """Compile one variant with the IR dump into a fresh folder; read what reached LLVM and the ISA."""
    d = tempfile.mkdtemp(prefix="kb_attr_")
    os.environ["FLYDSL_DUMP_IR"] = "1"
    os.environ["FLYDSL_DUMP_DIR"] = d
    try:
        a = torch.randn(m, 1536, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(6144, 1536, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(m, 6144, dtype=torch.bfloat16, device="cuda")
        error = None
        try:
            mod.make_run(m, **attr)(a=a, b=b, trans_b=True, bias=None, out_dtype=None, out=out)
            torch.cuda.synchronize()
        except Exception as exc:  # an error is a result here: the page says a dropped attribute gives none
            error = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        os.environ.pop("FLYDSL_DUMP_IR", None)
        os.environ.pop("FLYDSL_DUMP_DIR", None)
    ll = glob.glob(d + "/**/*_llvm_ir.ll", recursive=True)
    s = glob.glob(d + "/**/*_final_isa.s", recursive=True)
    facts = {"error": error}
    if ll:
        text = Path(ll[0]).read_text()
        attrs = " ".join(re.findall(r"^attributes #\d+ = \{.*\}$", text, re.M))
        facts["in_llvm"] = 1.0 if f'"{attr_name}"' in attrs else 0.0
        facts["llvm_attrs"] = attrs[:300]
    if s:
        isa = Path(s[0]).read_text()
        def num(pat):
            hit = re.search(pat, isa)
            return float(hit.group(1)) if hit else -1.0
        facts["accum_offset"] = num(r"\.amdhsa_accum_offset (\d+)")
        facts["agpr_count"] = num(r"\.agpr_count:\s+(\d+)")
        facts["vgpr_count"] = num(r"\.vgpr_count:\s+(\d+)")
        facts["scratch_bytes"] = num(r"\.amdhsa_private_segment_fixed_size (\d+)")
        facts["v_accvgpr"] = float(len(re.findall(r"\bv_accvgpr_", isa)))
    # the last dumped pass whose module still names the attribute (the passes are numbered in order)
    stages = sorted(glob.glob(d + "/**/[0-9][0-9]_*", recursive=True))
    named = [i for i, p in enumerate(stages) if f'"{attr_name}"' in Path(p).read_text()]
    facts["last_pass_naming_it"] = float(named[-1]) if named else -1.0
    if named and named[-1] + 1 < len(stages):
        facts["dropped_after"] = Path(stages[named[-1]]).name + " -> " + Path(stages[named[-1] + 1]).name
    return facts


def run():
    points = []
    mod = kb.load_dir(HERE / "gemm_attrs")
    # (m, attribute, value): agpr-alloc 192 of 256 registers a wave at 512 threads (accum_offset 64, the E11 build);
    # at m=1024 (256 threads, 512 a wave) 128; waves-per-eu asks for an occupancy the default build does not have
    cases = [(4096, "amdgpu-agpr-alloc", "192"), (1024, "amdgpu-agpr-alloc", "128"),
             (1024, "amdgpu-waves-per-eu", "8,8")]
    routes = [("none", None, None), ("kernel call", "kernel", "llvm.passthrough"),
              ("launch", "launch", "llvm.passthrough"), ("kernel call", "kernel", "passthrough"),
              ("launch", "launch", "passthrough")]
    seen = {}
    for m, name, val in cases:
        for route, where, key in routes:
            if where is None and (m, name) != seen.setdefault(m, (m, name)):
                continue  # the default build of this m is read once
            attr = {} if where is None else {"ATTR_WHERE": where, "ATTR_KEY": key, "ATTR_ENTRIES": ((name, val),)}
            f = _isa_facts(mod, m, attr, name)
            place = {"op": "gemm", "n": 6144, "k": 1536, "m": m, "attribute": f"{name}={val}" if where else "none",
                     "route": route, "key": key or "-"}
            orig = m == 4096 and name == "amdgpu-agpr-alloc"
            print(place, f, flush=True)
            for what in ("in_llvm", "accum_offset", "agpr_count", "vgpr_count", "scratch_bytes", "v_accvgpr",
                         "last_pass_naming_it"):
                if what in f:
                    points.append(kb.value(place, [f[what]], what=what, unit="count", original=orig, line=LINE,
                                           dropped_after=f.get("dropped_after")))
            points.append(kb.value(place, [0.0 if f["error"] is None else 1.0], what="compile_error",
                                   unit="flag", original=orig, line=LINE, error=f["error"]))

    # the delivered kernel itself passes rocdl.flat_work_group_size in .launch(value_attrs=...) at 512 threads:
    # is the function's amdgpu-flat-work-group-size there because of it, or because of known_block_size?
    for no_fwgs in (False, True):
        f = _isa_facts(mod, 4096, {"NO_FWGS": no_fwgs}, "amdgpu-flat-work-group-size")
        place = {"op": "gemm", "n": 6144, "k": 1536, "m": 4096,
                 "attribute": "none" if no_fwgs else "rocdl.flat_work_group_size=512,512 (delivered)",
                 "route": "none" if no_fwgs else "launch", "key": "-"}
        print(place, f, flush=True)
        points.append(kb.value(place, [f["in_llvm"]], what="flat_work_group_size_in_llvm", unit="count",
                               line=LINE, llvm_attrs=f.get("llvm_attrs")))
        points.append(kb.value(place, [f["vgpr_count"]], what="vgpr_count", unit="count", line=LINE))

    # does the attribute that took effect matter for time? (dump off: fresh builds)
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": 1536}, workloads=[{"m": 4096}]))
    default = mod.make_run(4096)
    agpr = mod.make_run(4096, ATTR_WHERE="kernel", ATTR_KEY="llvm.passthrough",
                        ATTR_ENTRIES=(("amdgpu-agpr-alloc", "192"),))
    for case in task.cases:
        for label, fn in (("default", default), ("agpr192", agpr)):
            print(case, label, kb.accuracy(task, fn, case), flush=True)
        t = kb.time_kernels(task, case, {"default": default, "default_again": default, "agpr192": agpr})
        m = int(kb._case_axes(case)["m"])
        place = {"op": "gemm", "n": 6144, "k": 1536, "m": m}
        points.append(kb.point(place, t["default"], t["default_again"], labels=(
            "256x384 tile default regs", "256x384 tile default regs (again)"), control=True, line=LINE))
        points.append(kb.point(place, t["default"], t["agpr192"], labels=(
            "256x384 tile default regs", "256x384 tile agpr-alloc 192 via kernel call"), claim=None,
            original=True, line=LINE))
    return {"points": points, "finding": "which route and key carried an LLVM function attribute into the ISA "
                                         "of the delivered bf16 GEMM, read from its LLVM IR and ISA"}
