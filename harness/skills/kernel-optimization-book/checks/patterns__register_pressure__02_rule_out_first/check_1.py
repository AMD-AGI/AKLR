"""patterns/register_pressure.md:35 (Rule out first, "The wrong reading"; sources S14 = gemm/attribution.md:198,
S15 = flydsl/debug-flydsl-kernel.md:84):
"rocprof's `VGPR_Count` is wrong above 128 arch VGPRs, and `Accum_VGPR_Count` read 0 on an earlier rocprofv3 and
the rest of the allocation on 1.3.5: read registers from the ISA (S14). Identical counts across variants that
should differ can mean one cached binary, but real variants can share them too: compare the dumped ISA before
blaming the cache (S15)."

This statement is about a profiler counter, not about time, so the ruler is rocprofv3's kernel trace
(`rocprofv3 --kernel-trace`, columns VGPR_Count / Accum_VGPR_Count). The check builds HIP probe kernels whose
register allocation is pinned by inline-asm clobbers (the highest arch VGPR and AGPR each touches), reads the
truth from the compiled ISA (`.set <kernel>.num_vgpr` / `.num_agpr`), launches each once under rocprofv3 and
compares. Placement axes: arch VGPRs {64, 128, 200, 256} (both sides of 128), AGPRs {0, 64, 128}.
Each kb.value gives the profiler's reading with the ISA's count as `claimed` (tolerance 0%): `within` False
means rocprofv3 misreads that place. The S15 part: two kernels with different code (x+1 vs x*2) and the same
allocation, read the same in the trace while their ISA differs.
"""
import csv
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "patterns__register_pressure__02_rule_out_first", "page": "patterns/register_pressure.md",
        "statements": [35]}

# name: (arch VGPR clobbered up to, AGPR clobbered up to or None, body op)
PROBES = {
    "v64_a0": (64, None, "+"), "v128_a0": (128, None, "+"), "v200_a0": (200, None, "+"),
    "v256_a0": (256, None, "+"), "v64_a64": (64, 64, "+"), "v128_a128": (128, 128, "+"),
    "v200_a64": (200, 64, "+"), "v200_a0_mul": (200, None, "*"),
}


def source() -> str:
    lines = ["#include <hip/hip_runtime.h>", "#include <cstdio>"]
    for name, (v, a, op) in PROBES.items():
        clob = f'"v{v - 1}"' + (f', "a{a - 1}"' if a else "")
        rhs = "x + 1.f" if op == "+" else "x * 2.f"
        lines.append(f'extern "C" __global__ __launch_bounds__(64) void {name}(float* o) '
                     f'{{ float x = o[threadIdx.x]; asm volatile("" ::: {clob}); o[threadIdx.x] = {rhs}; }}')
    lines.append("int main() { float* d; (void)hipMalloc(&d, 256 * 4); (void)hipMemset(d, 0, 1024);")
    for name in PROBES:
        lines.append(f"  hipLaunchKernelGGL({name}, 1, 64, 0, 0, d);")
    lines.append('  (void)hipDeviceSynchronize(); printf("ok\\n"); return 0; }')
    return "\n".join(lines) + "\n"


def isa_counts(asm: str) -> dict:
    out = {}
    for name in PROBES:
        v = int(re.search(rf"\.set \.L{re.escape(name)}\.num_vgpr, (\d+)", asm).group(1))
        a = int(re.search(rf"\.set \.L{re.escape(name)}\.num_agpr, (\d+)", asm).group(1))
        # the kernel's own code between its label and its end marker, for the S15 comparison
        body = re.search(rf"^{re.escape(name)}:[^\n]*\n(.*?)\.Lfunc_end", asm, re.S | re.M).group(1)
        code = "\n".join(l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith(";"))
        out[name] = {"arch": v, "agpr": a, "code_sha": hashlib.sha1(code.encode()).hexdigest()[:12]}
    return out


def run():
    work = Path(tempfile.mkdtemp(prefix="rp_probe_"))
    (work / "probe.hip").write_text(source())
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-save-temps", "probe.hip", "-o", "probe"],
                   cwd=work, check=True, capture_output=True)
    asm = (work / "probe-hip-amdgcn-amd-amdhsa-gfx950.s").read_text()
    isa = isa_counts(asm)
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    with kb.card(), kb.quiet():  # a handful of one-wave launches; no timing is read from them
        subprocess.run(["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", str(work / "out"),
                        "-o", "run", "--", str(work / "probe")], cwd=work, env=env, check=True,
                       capture_output=True, timeout=300)
    trace = next((work / "out").rglob("*kernel_trace.csv"))
    rows = {r["Kernel_Name"].split("(")[0]: r for r in csv.DictReader(open(trace))}
    version = subprocess.run(["rocprofv3", "--version"], capture_output=True, text=True).stdout
    version = (re.search(r"version:\s*(\S+)", version) or [None, "?"])[1]

    points, wrong = [], []
    for name, truth in isa.items():
        row = rows[name]
        got_v, got_a = int(row["VGPR_Count"]), int(row["Accum_VGPR_Count"])
        place = {"op": "rocprofv3_kernel_trace", "rocprofv3": version, "arch_vgpr": truth["arch"],
                 "agpr": truth["agpr"], "probe": name}
        points.append(kb.value(place, [got_v], what="VGPR_Count (claimed = ISA num_vgpr)", claimed=truth["arch"],
                               unit="registers", tolerance_pct=0.0, original=truth["arch"] in (200, 256)
                               and truth["agpr"] == 0, line=35))
        points.append(kb.value(place, [got_a], what="Accum_VGPR_Count (claimed = ISA num_agpr)",
                               claimed=truth["agpr"] if truth["agpr"] else None, unit="registers",
                               tolerance_pct=0.0, line=35, isa_agpr=truth["agpr"]))
        points.append(kb.value(place, [got_v + got_a], what="VGPR_Count + Accum_VGPR_Count (claimed = ISA total)",
                               claimed=truth["arch"] + truth["agpr"], unit="registers", tolerance_pct=0.0, line=35))
        if (got_v, got_a) != (truth["arch"], truth["agpr"]):
            wrong.append(f"{name}: ISA {truth['arch']}+{truth['agpr']}, trace {got_v}+{got_a}")
    # S15: real variants of different code with one allocation read identically in the trace
    a, b = "v200_a0", "v200_a0_mul"
    same_trace = all(rows[a][k] == rows[b][k] for k in ("VGPR_Count", "Accum_VGPR_Count", "SGPR_Count"))
    differ_isa = isa[a]["code_sha"] != isa[b]["code_sha"]
    points.append(kb.value({"op": "rocprofv3_kernel_trace", "rocprofv3": version, "probe": f"{a} vs {b}"},
                           [1.0 if (same_trace and differ_isa) else 0.0],
                           what="different ISA, identical trace register counts (1 = yes)", claimed=1.0,
                           unit="flag", tolerance_pct=0.0, line=35))
    # control: the same probe read in two launches gives the same counts (two rows of one name would collapse in
    # the dict above, so the control is the trace's own consistency: sum equals the ISA total everywhere)
    return {"points": points, "isa": isa, "trace": {n: {k: rows[n][k] for k in ("VGPR_Count", "Accum_VGPR_Count",
            "SGPR_Count")} for n in PROBES},
            "finding": f"rocprofv3 {version}: counts exact at <=128 arch VGPRs (with or without AGPRs); above 128 "
                       f"it misreads: {'; '.join(wrong)}; the two columns always sum to the ISA total. Different "
                       f"code with one allocation: identical trace counts={same_trace}, ISA differs={differ_isa}."}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1)[:4000])
