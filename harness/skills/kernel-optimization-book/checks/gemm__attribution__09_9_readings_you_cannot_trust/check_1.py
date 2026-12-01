"""gemm/attribution.md §9, line 198 (E33, E44):
"rocprof's `VGPR_Count` is wrong above 128 architectural VGPRs: on rocprofv3 1.3.5 it read 72 for 200 and 128
for 256, with the rest in `Accum_VGPR_Count` (E44); an earlier rocprofv3 read 128 for a 256-VGPR GEMM and
`Accum_VGPR_Count` 0 (E33). Read registers from the ISA."

Kernels whose register use is fixed by an inline-asm clobber of the highest register (prof.VGPR_KERNELS), built
with hipcc; the assembler's .vgpr_count / .agpr_count against rocprofv3's kernel-trace VGPR_Count and
Accum_VGPR_Count, 3 dispatches of each kernel (one profiled process). Not a timing: the ruler is the profiler's
own CSV against the ISA metadata.

Then delivered FlyDSL GEMMs (DELIVERED) run under rocprofv3's kernel trace (mb/flydsl_run.py), built in a fresh
FlyDSL cache with FLYDSL_DEBUG_DUMP_ASM=1, so the ISA that ran is read beside the trace."""
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import prof

META = {"order": "gemm__attribution__09_9_readings_you_cannot_trust", "page": "gemm/attribution.md",
        "statements": [198]}

CLAIMED = {(200, 0): (72, 128), (256, 0): (128, 128), (256, 256): (128, 384)}   # E44's readings


HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl"
DELIVERED = [  # impl, axes, case
    (f"{IMPLS}/gemm_n1536_k7168/17eecb89414d56ed.json", {"n": 1536, "k": 7168}, {"m": 4096}),
    (f"{IMPLS}/gemm_n1536_k7168/3710ec19de2ec868.json", {"n": 1536, "k": 7168}, {"m": 4096}),
    (f"{IMPLS}/gemm_n1536_k7168/3710ec19de2ec868.json", {"n": 1536, "k": 7168}, {"m": 16}),
    (f"{IMPLS}/gemm_n1024_k7168/339a1e8f35d37e20.json", {"n": 1024, "k": 7168}, {"m": 64}),
]


def delivered_points() -> tuple[list, list]:
    points, wrong = [], []
    for impl, axes, case in DELIVERED:
        d = Path(tempfile.mkdtemp(prefix="fly_"))
        out = prof.profile([sys.executable, HERE / "mb" / "flydsl_run.py", impl, json.dumps(axes), json.dumps(case)],
                           tag="fly", env={"FLYDSL_DEBUG_DUMP_ASM": "1", "FLYDSL_DUMP_DIR": str(d / "dump"),
                                           "FLYDSL_RUNTIME_CACHE_DIR": str(d / "cache"), "KBCHECK_NO_TRACER": "1"})
        isa = {}
        for s in d.glob("dump/*/*final_isa.s"):
            isa.update(prof.isa_counts(s.read_text()))
        for name, c in isa.items():
            reads = [(float(r["VGPR_Count"]), float(r["Accum_VGPR_Count"])) for r in prof.rows(out, "kernel_trace")
                     if r["Kernel_Name"].split("(")[0] == name]
            if not reads:
                continue
            arch = c["vgpr_count"] - c["agpr"] if c["agpr"] else c["vgpr_count"]
            place = {"op": "gemm", **axes, **case, "kernel": f"{Path(impl).parent.name}/{Path(impl).stem}:{name}",
                     "arch_vgprs": arch, "agprs": c["agpr"], "tool": "rocprofv3 kernel-trace"}
            points.append(kb.value(place, [r[0] for r in reads], what="VGPR_Count", unit="registers", claimed=arch,
                                   tolerance_pct=0.5, line=198, original=arch > 128, isa_vgpr_count=c["vgpr_count"]))
            points.append(kb.value(place, [r[1] for r in reads], what="Accum_VGPR_Count", unit="registers",
                                   claimed=c["agpr"] or None, tolerance_pct=0.5, line=198))
            points.append(kb.value(place, [r[0] + r[1] for r in reads], what="VGPR_Count + Accum_VGPR_Count",
                                   unit="registers", claimed=granule(c["next_free_vgpr"]), tolerance_pct=0.5, line=198,
                                   against="kernel descriptor .amdhsa_next_free_vgpr, granule 8",
                                   next_free_vgpr=c["next_free_vgpr"], accum_offset=c["accum_offset"]))
            if abs(reads[0][0] - arch) > 0.5:
                wrong.append(f"{name} ({arch}+{c['agpr']}): {reads[0][0]:.0f}/{reads[0][1]:.0f}")
            if c["next_free_vgpr"] > c["vgpr_count"]:
                wrong.append(f"{name}: descriptor allocates {c['next_free_vgpr']} VGPRs, metadata .vgpr_count "
                             f"{c['vgpr_count']}, rocprof sum {reads[0][0] + reads[0][1]:.0f}")
    return points, wrong


def granule(n: int) -> int:
    return (n + 7) // 8 * 8


def run():
    exe, isa = prof.build_vgpr()
    seen = {}
    for _ in range(3):
        out = prof.profile([exe], tag="vgpr")
        for r in prof.rows(out, "kernel_trace"):
            seen.setdefault(r["Kernel_Name"].split("(")[0], []).append((float(r["VGPR_Count"]),
                                                                        float(r["Accum_VGPR_Count"])))
    points, wrong = [], []
    for v, a in prof.VGPR_KERNELS:
        name = f"vg{v}_ag{a}"
        mangled = next(k for k in isa if name in k)
        arch, agpr = isa[mangled]["vgpr_count"] - isa[mangled]["agpr"] if a else isa[mangled]["vgpr_count"], isa[mangled]["agpr"]
        reads = seen[name]
        place = {"op": "profiler_vgpr_count", "arch_vgprs": arch, "agprs": agpr, "tool": "rocprofv3 kernel-trace"}
        cv, ca = CLAIMED.get((v, a), (None, None))
        points.append(kb.value(place, [r[0] for r in reads], what="VGPR_Count", unit="registers",
                               claimed=cv if cv is not None else arch, tolerance_pct=0.5, line=198,
                               original=(v, a) in CLAIMED, isa_arch_vgprs=arch, isa_agprs=agpr))
        points.append(kb.value(place, [r[1] for r in reads], what="Accum_VGPR_Count", unit="registers",
                               claimed=ca, tolerance_pct=0.5, line=198, original=(v, a) in CLAIMED))
        points.append(kb.value(place, [r[0] + r[1] for r in reads], what="VGPR_Count + Accum_VGPR_Count",
                               unit="registers", claimed=granule(isa[mangled]["next_free_vgpr"]),
                               tolerance_pct=0.5, line=198, against="kernel descriptor .amdhsa_next_free_vgpr, granule 8",
                               accum_offset=isa[mangled]["accum_offset"]))
        if abs(reads[0][0] - arch) > 0.5:
            wrong.append(f"{arch}+{agpr}: {reads[0][0]:.0f}/{reads[0][1]:.0f}")
    more, wrong_delivered = delivered_points()
    points += more
    wrong += wrong_delivered
    # control: the same kernel's VGPR_Count in its first and its last profiled dispatch
    first = seen["vg200_ag0"]
    points.append(kb.value({"op": "profiler_vgpr_count", "arch_vgprs": 200, "agprs": 0, "tool": "control"},
                           [first[-1][0]], what="VGPR_Count, last dispatch", unit="registers",
                           claimed=first[0][0], tolerance_pct=0.5, line=198, control=True))
    return {"points": points,
            "finding": "VGPR_Count differs from the ISA's architectural count, or the metadata from the "
            "descriptor, at " + "; ".join(wrong)}
