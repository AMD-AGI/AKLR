"""attention/mfma_layout.md, section "8. fp8 MFMAs", line 171 (evidence E17), with line 188 read off the same kernels:

  "Only the wide-K f8f6f4 forms raise throughput: 16x16x128 and 32x32x64 do 4x the K of the bf16 atoms in 2x the
  cycles. The legacy fp8 forms (16x16x32_fp8_fp8, 32x32x16_fp8_fp8) take the bf16 cycle counts for the same K
  (32 cycles per 32x32x16_fp8_fp8, the same as bf16). [...] Moving a forward's P.V to the legacy fp8 form bought
  no MFMA throughput."

E17's kernel (a hd64 FlyDSL attention forward) is not on this machine. The relation is one of the instructions, so
it is measured on a probe (mfma_bench.hip): every wave of a grid issues a loop of one MFMA form on register
operands (two operand sets alternating, CH independent accumulators). Arms of one place do the same FLOPs: the
bf16 and legacy fp8 forms run ITERS iterations, the wide forms ITERS/4.

Two rulers:
  - kbcheck's graph timer (wall time of the kernel, all arms paired by round) for the comparisons;
  - cycles per MFMA from s_memtime (the shader-clock counter) read by every wave around its loop, divided by the
    MFMAs it issued and multiplied by nothing else: one wave per SIMD except at the 'waves_per_simd=2' place,
    where the per-wave count is divided by 2. These launches run inside kbcheck's card() and quiet().
  The clock each arm ran at (MHz) = cycles of a wave / its wall time.
"""
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "attention__mfma_layout__08_8_fp8_mfmas", "page": "attention/mfma_layout.md",
        "statements": [171, 188]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# atom -> (bf16 form, legacy fp8 form, wide f8f6f4 form, the K of each)
ATOMS = {"32x32": ("bf16_32x32x16", "fp8_32x32x16", "f8f6f4_32x32x64", "f8f6f4s_32x32x64"),
         "16x16": ("bf16_16x16x32", "fp8_16x16x32", "f8f6f4_16x16x128", "f8f6f4s_16x16x128")}
CLAIMED_CYCLES = {"bf16_32x32x16": 32, "fp8_32x32x16": 32, "f8f6f4_32x32x64": 64, "f8f6f4s_32x32x64": 64,
                  "bf16_16x16x32": 16, "fp8_16x16x32": 16, "f8f6f4_16x16x128": 32, "f8f6f4s_16x16x128": 32}
LABEL = {"bf16": "bf16 MFMA", "fp8": "legacy fp8_fp8 MFMA (same K as bf16)", "f8f6f4": "wide-K f8f6f4 MFMA (4x K)",
         "f8f6f4s": "wide-K f8f6f4 MFMA, scaled form, scale 1.0"}

# place: atom, accumulator chains, blocks of 4 waves (256 = one per CU), operand data
PLACES = [
    dict(atom="32x32", chains=8, blocks=256, data="random", iters=1000, original=True),
    dict(atom="32x32", chains=8, blocks=256, data="zeros", iters=1000),
    dict(atom="32x32", chains=8, blocks=32, data="random", iters=1000),
    dict(atom="32x32", chains=8, blocks=512, data="random", iters=500),
    dict(atom="32x32", chains=1, blocks=256, data="random", iters=4000),
    dict(atom="16x16", chains=8, blocks=256, data="random", iters=2000),
    dict(atom="16x16", chains=8, blocks=32, data="random", iters=2000),
]


def cycles_per_mfma(launch, cyc, waves, mfmas, waves_per_simd):
    readings = []
    with kb.card():
        with kb.quiet():
            for _ in range(5):
                cyc.zero_()
                launch()
                torch.cuda.synchronize()
                readings.append(cyc[:waves].double().mean().item() / mfmas / waves_per_simd)
    return readings


def run():
    module = Module(HERE / "mfma_bench.hip")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    gen = torch.Generator(device="cuda").manual_seed(0)
    # bytes whose bf16 pairs and fp8 codes are finite and moderate: clear the top bit of every exponent
    random_src = (torch.randint(0, 2 ** 31 - 1, (64 * 8 * 4,), dtype=torch.int32, device="cuda", generator=gen)
                  & 0x3F3F3F3F)
    zero_src = torch.zeros_like(random_src)
    out = torch.zeros(4, device="cuda")
    cyc = torch.zeros(512 * 4, dtype=torch.int64, device="cuda")
    points = []
    for p in PLACES:
        src = random_src if p["data"] == "random" else zero_src
        forms = ATOMS[p["atom"]]
        wps = max(1, p["blocks"] // 256)
        place = {"op": "mfma_probe", "atom": p["atom"], "chains": p["chains"], "busy_cus": min(256, p["blocks"]),
                 "waves_per_simd": wps, "operands": p["data"]}
        arms, mfmas = {}, {}
        for form in forms:
            iters = p["iters"] // (4 if form.startswith("f8f6f4") else 1)
            arms[form] = module.launcher(f"{form}_c{p['chains']}", p["blocks"], 256, src, out, cyc, iters)
            mfmas[form] = iters * p["chains"]
        control = p.get("original", False)
        if control:
            arms["bf16 copy"] = arms[forms[0]]
        times = kb.time_arms(task, arms, rounds=16)
        bf16, fp8, wide, wides = forms
        lab = lambda f: f"{LABEL[f.split('_')[0]]} {f.split('_', 1)[1]}"
        points.append(kb.point(place, times[bf16], times[fp8], labels=(lab(bf16), lab(fp8)), claim="tie",
                               original=p.get("original", False), line=171,
                               what="same FLOPs: legacy fp8 vs bf16"))
        points.append(kb.point(place, times[wide], times[bf16], labels=(lab(wide), lab(bf16)), claim="a",
                               original=p.get("original", False), line=171, what="same FLOPs: wide-K vs bf16"))
        points.append(kb.point(place, times[wide], times[fp8], labels=(lab(wide), lab(fp8)), claim="a",
                               line=171, what="same FLOPs: wide-K vs legacy fp8"))
        points.append(kb.point(place, times[wide], times[wides], labels=(lab(wide), lab(wides)), claim=None,
                               line=171, what="scaled vs unscaled wide form"))
        points.append(kb.value(place, [w / b for w, b in zip(times[wide], times[bf16])],
                               what=f"wall time of {wide} over {bf16} at the same FLOPs", claimed=0.5, unit="x",
                               line=171))
        if control:
            points.append(kb.point(place, times[bf16], times["bf16 copy"], labels=(lab(bf16), lab(bf16) + " (copy)"),
                                   control=True, line=171))
        for form in forms:
            cycles = cycles_per_mfma(arms[form], cyc, p["blocks"] * 4, mfmas[form], wps)
            if p["chains"] == 8:
                points.append(kb.value(place, cycles, what=f"cycles per {form} MFMA (s_memtime)",
                                       claimed=CLAIMED_CYCLES[form], unit="cycles", line=171,
                                       original=p.get("original", False)))
            else:
                points.append(kb.value(place, cycles, what=f"cycles per {form} MFMA, dependent chain (s_memtime)",
                                       unit="cycles", line=171))
            per_wave = statistics.fmean(cycles) * mfmas[form] * wps
            points.append(kb.value(place, [per_wave / t for t in times[form]], what=f"shader clock under {form}",
                                   unit="MHz", line=171))
    # line 188: the f32 accumulator registers one MFMA writes, and the kernel's VGPRs, per form (hipcc's ISA)
    asm_file = HERE / "build" / "mfma_bench.s"
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-S", "--cuda-device-only", str(HERE / "mfma_bench.hip"),
                    "-o", str(asm_file)], check=True, capture_output=True)
    asm = asm_file.read_text()
    for atom, forms in ATOMS.items():
        for form in forms[:3]:
            kernel = f"{form}_c8"
            body = asm.split(f"\n{kernel}:", 1)[1].split("s_endpgm", 1)[0]
            lo, hi = map(int, re.search(r"v_mfma\S* [va]\[(\d+):(\d+)\]", body).groups())
            vgprs = int(re.search(rf"\.name:\s+{kernel}\s.*?\.vgpr_count:\s+(\d+)", asm, re.S).group(1))
            place = {"op": "mfma_probe", "atom": atom, "form": form, "chains": 8, "operand_sets": 2}
            points.append(kb.value(place, [hi - lo + 1], what="accumulator dwords per MFMA per lane",
                                   claimed=16 if atom == "32x32" else 4, unit="VGPRs", line=188))
            points.append(kb.value(place, [vgprs], what="kernel VGPRs (8 accumulators + 2 operand sets)",
                                   unit="VGPRs", line=188))
    return {"points": points,
            "finding": "per-MFMA cycles from s_memtime vs wall time from the graph timer; see the clock values"}
