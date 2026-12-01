"""patterns/register_pressure.md, section "Candidate techniques", line 62 (evidence E1):
"Not a register cap to make room - in FlyDSL v0.3.2 `maxnreg` does not cap registers, and a cap through the
`amdgpu-num-vgpr` attribute spilled once it cut 4 or more registers (144 -> 140: 1.6x slower), and the 2-register
cuts that did not spill (130 -> 128) ran no faster (field, E1) (S29)."

Arms: the delivered bf16 GEMM n1024 k4096 (aiter/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json) as is
(cap_none) and with value_attrs={"llvm.passthrough": [["amdgpu-num-vgpr", N]]} on its two tiled kernels (cap_N,
written by make_variants.py). gemm_kernel (plain MFMA, 128x128 tile, 4 waves; m not in the builder's tables: 3072,
8192) has 192 VGPRs; gemm_lds_kernel (DMA by inline asm, 8 waves; m=4096) 100 arch + AGPR = 169. Registers and
spills are read from each arm's final ISA in this process and recorded in the place.
"""
import os, sys, re, glob, tempfile
_DUMP = tempfile.mkdtemp()
os.environ.update(FLYDSL_RUNTIME_ENABLE_CACHE="0", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=_DUMP)
sys.path.insert(0, "/exp")
import kbcheck as kb
from pathlib import Path

META = {"order": "patterns__register_pressure__03_candidate_techniques", "page": "patterns/register_pressure.md",
        "statements": [62]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
LINE = 62
# (axes, workloads, caps): plain-MFMA path at two m, the inline-asm LDS path at 4096^3 (the evidence's size)
PLACES = [({"n": 1024, "k": 4096}, [{"m": 3072}, {"m": 8192}], ["95", "94", "84", "64"]),
          ({"n": 4096, "k": 4096}, [{"m": 4096}], ["32"])]


def _isa(kernel_run, task, case):
    for f in glob.glob(f"{_DUMP}/**/*.s", recursive=True):
        os.remove(f)                                   # the dump reuses its folder names: read only this compile
    acc = kb.accuracy(task, kernel_run, case)
    regs = None
    for f in sorted(glob.glob(f"{_DUMP}/**/*.s", recursive=True)):
        if not re.search(r"/(gemm_kernel|gemm_lds_kernel)_\d+/", f):
            continue
        t = open(f).read()
        g = lambda key: int(re.findall(rf"\.{key}:?\s+(\d+)", t)[0])
        regs = {"kernel": Path(f).parent.name.rsplit("_", 1)[0], "vgpr_total": g("amdhsa_next_free_vgpr"),
                "arch_vgpr": g("amdhsa_accum_offset"), "spills": g("vgpr_spill_count"),
                "scratch_ops": len(re.findall(r"scratch_(load|store)", t))}
    return acc, regs


def run():
    points, notes = [], []
    for axes, workloads, caps in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes=axes, workloads=workloads))
        for case in task.cases:
            m = int(case.split("=")[1])
            arms, regs = {}, {}
            for cap in ["none"] + caps:
                k = kb.load_dir(HERE / f"cap_{cap}")   # one folder per variant: a fresh module, cache off
                acc, r = _isa(k.run, task, case)
                snr = acc["out"]["snr_db"]
                assert snr >= 60, (case, cap, acc)    # the delivered kernel is bit-exact to the baseline here
                arms[cap], regs[cap] = k.run, r
                notes.append(f"m={m} n={axes['n']} cap={cap}: {r} snr={snr}")
            arms["none_again"] = arms["none"]
            times = kb.time_kernels(task, case, arms, baseline=False)
            base = {"op": "gemm", "m": m, **axes, "kernel": regs["none"]["kernel"]}
            points.append(kb.point({**base, "arm": "uncapped vs uncapped"}, times["none_again"], times["none"],
                                   labels=("uncapped", "uncapped again"), control=True, line=LINE))
            for cap in caps:
                r0, r = regs["none"], regs[cap]
                place = {**base, "num_vgpr_attr": int(cap), "vgpr_total": f"{r0['vgpr_total']}->{r['vgpr_total']}",
                         "spills": r["spills"]}
                # the statement: a cap that spills is slower (uncapped wins); one that does not spill gains nothing
                claim = "b" if r["spills"] > 0 else "tie"
                points.append(kb.point(place, times[cap], times["none"],
                                       labels=(f"amdgpu-num-vgpr={cap} ({r['vgpr_total']} regs, {r['spills']} spills)",
                                               f"uncapped ({r0['vgpr_total']} regs)"),
                                       claim=claim, original=False, line=LINE))
    return {"points": points, "finding": "; ".join(notes)}
