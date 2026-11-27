"""gemm/attribution.md section 8, "Upper bounds for 'hide it under the MFMAs'".

Line 168 (E24, E25, E26, E27, E40): "A `v_mfma_f32_16x16x32_bf16` offers 8 cycles of shadow on gfx950.
`SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` reads 16 cycles for it, and a microbenchmark shows it blocks VALU issue
on its SIMD for 8 of them: one `v_exp_f32` or two `v_mul_f32` fit per MFMA. The same microbenchmark gives
`v_mfma_f32_32x32x16_bf16` 32 cycles with a 24-cycle shadow; the 12-cycle shadow belongs to
`v_mfma_f32_16x16x16_bf16` (64-bit A/B, 16 cycles, half the FLOP rate). ... an A6W4 GEMM issuing the f8f6f4 atom on
fp6 x fp4 operands also read 16. ... `v_mfma_f32_16x16x128_f8f6f4` with fp8 A and B reads 32 ... Its fp4 form is
shorter ... so read its ratio rather than assuming 32. The ceiling for interleaving work is the pipe cycles less
the issue block, per MFMA in the phase: `8 x MFMAs` for the bf16 atom above."

Line 183 (E29), the general part: "At two or more waves per SIMD ... Other waves fill most gaps." Measured here as
whether VALU work of a second wave on the same SIMD issues under a first wave's MFMAs (split rows).

Line 187 (E32): "Count `v_exp_f32` at 8 cycles in any per-pipe census".
Line 191 (E32): "`v_exp_f32` (also `v_log_f32`, `v_rcp_f32`, `v_sqrt_f32`) takes 8 cycles per wave64 instruction
on gfx950, against 4 for `v_mul_f32` from one wave; at two or more waves per SIMD plain VALU reaches 2 cycles per
SIMD and exp stays at 8".

Rulers (not kbcheck's graph timer: these statements are about issue cycles and a profiler counter):
  - cycles: an inline-asm microbenchmark (ubench.py beside this file), one workgroup on one CU, s_memtime around a
    loop, slope between 32 and 64 unrolled copies per trip; 7 launch pairs a variant, each inside kb.quiet() with
    the card held, so nothing else runs on the GPU.
  - PMC: rocprofv3 --pmc SQ_VALU_MFMA_BUSY_CYCLES SQ_INSTS_MFMA on a standalone HIP executable per MFMA format
    (a C program: rocprofv3 counter collection hangs on a torch process here), inside kb.quiet(). The counters
    are device-wide: read without the card held they include the pad's MFMAs (16x16x32 read 130775 per MFMA).
"""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import ubench  # noqa: E402

META = {"order": "gemm__attribution__08_8_upper_bounds_for_hide_it_under_the_mfm", "page": "gemm/attribution.md",
        "statements": [168, 183, 187, 191]}

# MFMA: (pipe cycles the page gives, issue block X the page gives (pipe - shadow), or None where it gives none)
CLAIM = {"16x16x32_bf16": (16, 8), "32x32x16_bf16": (32, 8), "16x16x16_bf16": (16, 4),
         "16x16x128_f8f6f4_fp8": (32, None), "16x16x128_f8f6f4_fp6xfp4": (16, None),
         "16x16x128_f8f6f4_fp4": (None, None)}
SWEEP = {  # k VALU after each MFMA, chosen on both sides of the knee the page's model predicts
    "16x16x32_bf16": {"mul": [1, 2, 3, 4], "exp": [1, 2]},
    "32x32x16_bf16": {"mul": [5, 6, 7, 8], "exp": [2, 3, 4]},
    "16x16x16_bf16": {"mul": [2, 3, 4], "exp": [1, 2]},
    "16x16x128_f8f6f4_fp8": {"mul": [5, 6, 7, 8], "exp": [2, 3, 4]},
    "16x16x128_f8f6f4_fp6xfp4": {"mul": [1, 2, 3, 4], "exp": [1, 2]},
    "16x16x128_f8f6f4_fp4": {"mul": [1, 2, 3, 4], "exp": [1, 2]},
}
RATE_OPS = ["mul", "exp", "log", "rcp", "sqrt"]
SPLIT = {"mul": [2, 3, 4, 6, 8], "exp": [1, 2, 3]}  # second wave's VALU per MFMA of the first, 16x16x32 bf16
SPLIT3 = {"mul": [1, 2, 3, 4], "exp": [1, 2]}  # 3 waves/SIMD: one MFMA wave, two VALU waves with k each per MFMA
BOTH2 = [2, 4, 6]  # 2 waves/SIMD, each issuing MFMA + k mul


def variants():
    v = {}
    for m in CLAIM:
        v[f"pipe_{m}"] = dict(mfma=m)
        v[f"pipedep_{m}"] = dict(mfma=m, dep=True)
        for op, ks in SWEEP[m].items():
            for k in ks:
                v[f"sh_{m}_{op}{k}"] = dict(mfma=m, k=k, op=op)
    for op in RATE_OPS:
        v[f"rate_{op}"] = dict(k=1, op=op)
    for op, ks in SPLIT.items():
        for k in ks:
            v[f"split_{op}{k}"] = dict(mfma="16x16x32_bf16", k=k, op=op, split=True)
    for op, ks in SPLIT3.items():
        for k in ks:
            v[f"split3_{op}{k}"] = dict(mfma="16x16x32_bf16", k=k, op=op, split=True)
    for k in BOTH2:
        v[f"both_mul{k}"] = dict(mfma="16x16x32_bf16", k=k, op="mul")
    return {name.replace("x", "X"): kw for name, kw in v.items()}  # C identifiers: keep them plain


PMC_MAIN = r"""
#include <cstdio>
#include <cstdlib>
extern "C" int launch_{name}_u64(unsigned long long* out, int iters, int threads);
int main() {{
  unsigned long long* out; if (hipMalloc(&out, 4096 * 8)) return 1;
  for (int i = 0; i < 64; ++i) if (launch_{name}_u64(out, 64, 256)) return 2;
  printf("ok\n"); return 0;
}}
"""


def pmc_ratio(bench, name):
    """SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA summed over 64 launches of the U=64 kernel, read by rocprofv3."""
    folder = Path(tempfile.mkdtemp(prefix="kb_pmc_"))
    src = folder / "main.hip"
    src.write_text("#include <hip/hip_runtime.h>\n" + PMC_MAIN.replace("{name}", name).replace("{{", "{")
                   .replace("}}", "}"))
    exe = folder / "main"
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", str(src), f"-L{bench.folder}", "-l:bench.so",
                    f"-Wl,-rpath,{bench.folder}", "-o", str(exe)], check=True, capture_output=True)
    with kb.quiet():
        subprocess.run(["rocprofv3", "--pmc", "SQ_VALU_MFMA_BUSY_CYCLES", "SQ_INSTS_MFMA", "-d", str(folder / "p"),
                        "-o", "p", "--output-format", "csv", "--", str(exe)], check=True, capture_output=True,
                       timeout=180)
    rows = list(csv.DictReader(open(next((folder / "p").rglob("*counter_collection.csv")))))
    busy = sum(float(r["Counter_Value"]) for r in rows if r["Counter_Name"] == "SQ_VALU_MFMA_BUSY_CYCLES")
    insts = sum(float(r["Counter_Value"]) for r in rows if r["Counter_Name"] == "SQ_INSTS_MFMA")
    return busy / insts, insts


def run():
    V = variants()
    bench = ubench.Bench(V)
    points, med = [], {}

    def read(name, waves=1):
        with kb.quiet():
            readings, simds = bench.cycles(name, waves)
        per_simd = {s: simds.count(s) for s in set(simds)}
        assert sorted(per_simd) == [0, 1, 2, 3] and set(per_simd.values()) == {waves}, (name, simds)
        if V[name].get("split"):  # wave i and wave i + 4 must share a SIMD: one issues MFMA, the other VALU
            assert all(simds[i] == simds[i + 4 * w] for i in range(4) for w in range(waves)), (name, simds)
        med[name] = sorted(readings)[len(readings) // 2]
        return readings

    def key(name):
        return name.replace("x", "X")

    kb.take_gpu()
    # the ruler's floor: one variant read twice
    a, b = read(key("pipe_16x16x32_bf16")), read(key("pipe_16x16x32_bf16"))
    points.append(kb.point({"op": "ubench", "instr": "v_mfma_f32_16x16x32_bf16", "waves_per_simd": 1}, a, b,
                           labels=("MFMA alone, read 1", "MFMA alone, read 2"), control=True, line=168))

    for m, (pipe, x) in CLAIM.items():
        for dep in (False, True):
            name = key(f"{'pipedep' if dep else 'pipe'}_{m}")
            points.append(kb.value({"op": "ubench", "instr": m, "chain": "dependent srcC" if dep else
                                    "4 independent accumulators", "waves_per_simd": 1}, read(name),
                                   what="cycles per MFMA (issue rate, one wave)", unit="cycles", claimed=pipe,
                                   tolerance_pct=3.0, original=(m == "16x16x32_bf16"), line=168))
        p = med[key(f"pipe_{m}")]
        for op, ks in SWEEP[m].items():
            for k in ks:
                cost = 8 if op == "exp" else 4
                model = None if x is None else max(pipe, x + cost * k)
                name = key(f"sh_{m}_{op}{k}")
                points.append(kb.value({"op": "ubench", "instr": m, "valu": f"v_{op}_f32", "valu_per_mfma": k,
                                        "waves_per_simd": 1}, read(name),
                                       what="cycles per MFMA + k VALU (one wave); claimed = max(pipe, X + cost*k)",
                                       unit="cycles", claimed=model, tolerance_pct=3.0,
                                       original=(m == "16x16x32_bf16"), line=168))
        # the shadow: pipe cycles less the issue block X, X read at the largest k past the knee
        op, k = "mul", max(SWEEP[m]["mul"])
        cyc = med[key(f"sh_{m}_{op}{k}")]
        shadow = p - (cyc - 4 * k)
        points.append(kb.value({"op": "ubench", "instr": m, "derived_from": f"{k} v_mul_f32 per MFMA",
                                "waves_per_simd": 1}, [shadow], what="shadow cycles (pipe - (cycles - 4k))",
                               unit="cycles", claimed=None if x is None else pipe - x, tolerance_pct=3.0,
                               original=(m == "16x16x32_bf16"), line=168))

    # PMC ratio per format, the ruler of E24-E27
    for m, (pipe, _) in CLAIM.items():
        ratio, insts = pmc_ratio(bench, key(f"pipe_{m}"))
        points.append(kb.value({"op": "ubench", "instr": m, "ruler": "rocprofv3 PMC"}, [ratio],
                               what="SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA", unit="cycles", claimed=pipe,
                               tolerance_pct=3.0, original=(m in ("16x16x32_bf16", "16x16x128_f8f6f4_fp8")),
                               line=168, insts_mfma=insts))

    # VALU issue rates, per SIMD
    for op in RATE_OPS:
        for waves in (1, 2, 4):
            readings = [r / waves for r in read(key(f"rate_{op}"), waves)]
            claimed = (4 if waves == 1 else 2) if op == "mul" else 8
            points.append(kb.value({"op": "ubench", "valu": f"v_{op}_f32", "waves_per_simd": waves}, readings,
                                   what="cycles per wave64 instruction per SIMD", unit="cycles", claimed=claimed,
                                   tolerance_pct=5.0, original=(op in ("mul", "exp") and waves in (1, 2, 4)),
                                   line=191))

    # a second wave on the same SIMD: wave A issues only MFMAs, wave B k VALU per MFMA of A
    for op, ks in SPLIT.items():
        for k in ks:
            name = key(f"split_{op}{k}")
            points.append(kb.value({"op": "ubench", "instr": "16x16x32_bf16", "arrangement":
                                    "wave A MFMA only, wave B VALU only, same SIMD", "valu": f"v_{op}_f32",
                                    "valu_per_mfma": k, "waves_per_simd": 2}, read(name, 2),
                                   what="cycles per MFMA of wave A (span of both waves)", unit="cycles",
                                   claimed=None, line=183))
    for op, ks in SPLIT3.items():
        for k in ks:
            name = key(f"split3_{op}{k}")
            points.append(kb.value({"op": "ubench", "instr": "16x16x32_bf16", "arrangement":
                                    "wave A MFMA only, waves B and C VALU only, same SIMD", "valu": f"v_{op}_f32",
                                    "valu_per_mfma": 2 * k, "waves_per_simd": 3}, read(name, 3),
                                   what="cycles per MFMA of wave A (span of the three waves)", unit="cycles",
                                   claimed=None, line=183))
    for k in BOTH2:
        name = key(f"both_mul{k}")
        points.append(kb.value({"op": "ubench", "instr": "16x16x32_bf16", "arrangement":
                                "both waves MFMA + k mul", "valu": "v_mul_f32", "valu_per_mfma": k,
                                "waves_per_simd": 2}, [r / 2 for r in read(name, 2)],
                               what="cycles per MFMA per SIMD", unit="cycles", claimed=None, line=183))
    return {"points": points, "medians": med,
            "finding": "issue cycles of MFMA formats, MFMA + k VALU in one wave, VALU rates per SIMD at 1/2/4 "
                       "waves, VALU of a second wave under a first wave's MFMAs; PMC busy/insts per format"}


if __name__ == "__main__":
    import json

    print(json.dumps(run()["medians"], indent=1))
