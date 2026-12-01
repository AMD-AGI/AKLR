"""moe/grouped_variable_k.md §4, line 93 (E35):
"The scaled MFMA instruction itself issues at the unscaled rate on fp8 operands with independent accumulators
(`grouped_lowprec.md` §4). It is not free everywhere *(field, E35)*: a scaled MFMA on the previous one's
accumulator took about 3 cycles more (not with an fp8 operand at 32x32x64), 16x16x128 on fp4 or fp6 took 18.5
cycles against 17.0, and a chip-wide fp8 MFMA-only loop ran 3-5% longer at a lower clock."

Arms: MFMA-only loops (mfma/mfma_bench.hip, built here with hipcc) that differ only in the encoding,
v_mfma_scale_f32_{16x16x128,32x32x64}_f8f6f4 with run-time scales against v_mfma_f32_*_f8f6f4 (the encoding
LLVM selects for constant-zero scales; the check asserts both in the disassembly), on the same operands.
"independent": 8 (16x16) / 4 (32x32) accumulators round-robin; "dependent": one accumulator chain.
Ruler: AKLR's graph timer (kbcheck.time_arms), the whole launch, all 256 CUs; waves_per_simd sets the grid
(256 threads a block: 256 blocks = 1 wave per SIMD, 512 = 2). A second ruler, E35's own: every wave writes the
s_memtime count of its MFMA loop (from before its first MFMA to after its last; it includes the wait for the two
operand loads, a few hundred cycles of ~10^5) and a reading is the median over the waves of the launch, divided by
the MFMAs a wave issues: cycles per MFMA. Those launches run inside kbcheck's card() and quiet() blocks (nothing else
on the GPU), 16 rounds of the two arms in a shuffled order, outside a graph and without a cache flush (operands
are registers; nothing is read in the loop). At 2 waves per SIMD a wave's span covers
the other wave's MFMAs only partly, so per-wave cycles are read for E35's numbers at 1 wave per SIMD.
"""
import ctypes
import random
import statistics
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__04_4_mx_the_lever_is_when_the_scales_are_lo",
        "page": "moe/grouped_variable_k.md", "statements": [93]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# loop trip counts chosen so every launch reads about 100-250 us
ITERS = {("m16", "ind"): 200, ("m32", "ind"): 200, ("m16", "dep"): 1600, ("m32", "dep"): 800}
FMT = ("fp8", "fp6", "fp4")


def build():
    out = Path(tempfile.mkdtemp(prefix="mfma_bench_")) / "mfma_bench.co"
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", "--no-gpu-bundle-output",
                    str(HERE / "mfma" / "mfma_bench.hip"), "-o", str(out)], check=True)
    objdump = Path(subprocess.run(["hipconfig", "--hipclangpath"], capture_output=True, text=True).stdout.strip())
    objdump = objdump / "llvm-objdump" if (objdump / "llvm-objdump").exists() else "llvm-objdump"
    dis = subprocess.run([str(objdump), "-d", str(out)], capture_output=True, text=True).stdout
    name, seen = None, {}
    for line in dis.splitlines():
        if line.endswith(">:"):
            name = line.split("<")[1][:-2]
        elif "v_mfma" in line:
            seen.setdefault(name, set()).add(line.split()[0])
    for kname, ops in seen.items():
        want = "v_mfma_scale_f32" if kname.endswith("_s") else "v_mfma_f32"
        assert all(op.startswith(want) for op in ops), (kname, ops)
    assert len(seen) == 24, seen.keys()
    return out


class Bench:
    def __init__(self, path):
        import torch
        torch.zeros(1, device="cuda")
        self.hip = ctypes.CDLL("libamdhip64.so.7")
        self.module = ctypes.c_void_p()
        assert self.hip.hipModuleLoad(ctypes.byref(self.module), str(path).encode()) == 0
        self.inp = torch.randint(0, 2**31 - 1, (512 * 8,), dtype=torch.int32, device="cuda")
        self.out = torch.empty(512 * 256, dtype=torch.float32, device="cuda")
        self.cyc = torch.zeros(512 * 4, dtype=torch.int64, device="cuda")
        self.funcs = {}

    def arm(self, name, iters, blocks, scale_a=127, scale_b=127):
        import torch
        func = ctypes.c_void_p()
        assert self.hip.hipModuleGetFunction(ctypes.byref(func), self.module, name.encode()) == 0
        args = (ctypes.c_void_p(self.inp.data_ptr()), ctypes.c_void_p(self.out.data_ptr()),
                ctypes.c_int(iters), ctypes.c_int(scale_a), ctypes.c_int(scale_b),
                ctypes.c_void_p(self.cyc.data_ptr()))
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        keep = (func, args, params)
        self.funcs[name, iters, blocks] = keep

        def launch():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            rc = self.hip.hipModuleLaunchKernel(keep[0], blocks, 1, 1, 256, 1, 1, 0, stream, keep[2], None)
            assert rc == 0, rc
        launch.blocks = blocks
        return launch

    def cycles(self, arms, per_wave, rounds=16):
        """s_memtime cycles per MFMA, median over the launch's waves, one reading per arm per round (paired)."""
        import torch
        out = {name: [] for name in arms}
        with kb.card():
            for name, launch in arms.items():
                launch()
            torch.cuda.synchronize()
            for index in range(rounds):
                with kb.quiet():
                    for name in random.Random(f"cyc:{index}").sample(list(arms), k=len(arms)):
                        launch = arms[name]
                        self.cyc.zero_()
                        launch()
                        torch.cuda.synchronize()
                        waves = self.cyc[: launch.blocks * 4].cpu().tolist()
                        assert min(waves) > 0
                        out[name].append(statistics.median(waves) / per_wave)
        return out


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    bench = Bench(build())
    points = []
    plan = []  # (shape, fmt, mode, waves_per_simd, claim)
    for shape in ("m16", "m32"):
        for fmt in FMT:
            # independent accumulators, 2 waves per SIMD chip-wide: E35 says unchanged except 16x16x128 fp4/fp6
            # (+8.8% cycles), and for fp8 the whole launch +3.1-4.6%
            claim = "a" if (shape == "m16" and fmt != "fp8") or fmt == "fp8" else "tie"
            plan.append((shape, fmt, "ind", 2, claim))
            # one accumulator chain, 1 wave per SIMD: about 3 cycles more, except 32x32x64 with fp8
            plan.append((shape, fmt, "dep", 1, "tie" if (shape == "m32" and fmt == "fp8") else "a"))
        # independent accumulators at 1 wave per SIMD: the clean per-wave cycles (E35: unchanged except 16x16x128
        # fp4/fp6, 17.03 -> 18.53)
        for fmt in FMT:
            plan.append((shape, fmt, "ind", 1, "a" if (shape == "m16" and fmt != "fp8") else "tie"))
    for shape, fmt, mode, wps, claim in plan:
        iters, blocks = ITERS[shape, mode], 256 * wps
        arms = {"unscaled": bench.arm(f"{shape}_{fmt}_{mode}_u", iters, blocks),
                "scaled": bench.arm(f"{shape}_{fmt}_{mode}_s", iters, blocks)}
        times = kb.time_arms(task, arms)
        mnk = "16x16x128" if shape == "m16" else "32x32x64"
        place = {"op": "mfma_microbench", "mfma": mnk, "operand": fmt,
                 "accumulators": "independent" if mode == "ind" else "one dependent chain",
                 "waves_per_simd": wps, "mfma_per_wave": iters * 8 * ((8 if shape == "m16" else 4) if mode == "ind" else 1)}
        labels = (f"unscaled v_mfma_f32_{mnk}_f8f6f4", f"scaled v_mfma_scale_f32_{mnk}_f8f6f4")
        points.append(kb.point({**place, "ruler": "launch time"}, times["unscaled"], times["scaled"],
                               labels=labels, claim=claim, original=True, line=93))
        cyc = bench.cycles(arms, place["mfma_per_wave"])
        # E35's per-wave cycles: unchanged on independent accumulators except 16x16x128 fp4/fp6 (incl. fp8: per-wave
        # unchanged chip-wide), about +3 on a dependent chain except 32x32x64 fp8
        cclaim = ("a" if (shape == "m16" and fmt != "fp8") else "tie") if mode == "ind" else claim
        cplace = {**place, "ruler": "s_memtime cycles per MFMA"}
        points.append(kb.point(cplace, cyc["unscaled"], cyc["scaled"], labels=labels, claim=cclaim,
                               original=True, line=93))
        for arm, label in zip(("unscaled", "scaled"), labels):
            points.append(kb.value({**cplace, "arm": label}, cyc[arm], what="cycles per MFMA", unit="cycles",
                                   line=93))
    # control: the same unscaled fp8 loop under two labels
    one = bench.arm("m16_fp8_ind_u", ITERS["m16", "ind"], 512)
    two = bench.arm("m16_fp8_ind_u", ITERS["m16", "ind"], 512)
    times = kb.time_arms(task, {"x": one, "y": two})
    points.append(kb.point({"op": "mfma_microbench", "mfma": "16x16x128", "operand": "fp8",
                            "accumulators": "independent", "waves_per_simd": 2, "arm": "control",
                            "ruler": "launch time"},
                           times["x"], times["y"], labels=("unscaled fp8 loop", "same loop again"),
                           control=True, line=93))
    one1 = bench.arm("m16_fp8_ind_u", ITERS["m16", "ind"], 256)
    two1 = bench.arm("m16_fp8_ind_u", ITERS["m16", "ind"], 256)
    cyc = bench.cycles({"x": one1, "y": two1}, ITERS["m16", "ind"] * 64)
    points.append(kb.point({"op": "mfma_microbench", "mfma": "16x16x128", "operand": "fp8",
                            "accumulators": "independent", "waves_per_simd": 1, "arm": "control",
                            "ruler": "s_memtime cycles per MFMA"},
                           cyc["x"], cyc["y"], labels=("unscaled fp8 loop", "same loop again"),
                           control=True, line=93))
    return {"points": points, "finding": "scaled vs unscaled f8f6f4 MFMA-only loops: per-wave s_memtime cycles per "
                                         "MFMA and chip-wide launch time, independent accumulators and one chain"}


if __name__ == "__main__":
    for p in run()["points"]:
        if p["kind"] == "comparison":
            print(kb.place_text(p["place"]), round(p["a_median"], 3), round(p["b_median"], 3), round(p["gap_pct"], 2), p["winner"])
        else:
            print(kb.place_text(p["place"]), p["what"], round(p["median"], 2))
