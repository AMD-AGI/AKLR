"""attention/schedule_sync.md section 9, lines 198, 200, 203 on E32's own ruler (rocprofv3 PMC SQ_WAVE_CYCLES):
198 "Dose <= the target body's ring depth. (E32) Within the depth: 0.96%, then 1.20-1.35% fewer wave cycles; one past
     it 14.4% more, two past 74.3% more."
200 "... The same 8 MFMAs after the whole next GEMM ... cost 23.3% more wave cycles"
203 "... a body whose MFMAs were already covering the approach to a fence: 1.98% more wave cycles"

E32's kernel (llama-8b D=128 FlyDSL attention backward of another project) is not on this machine. Same HIP loop as
check_1.py (handoff/loop.cpp). Ruler: rocprofv3 --pmc SQ_WAVE_CYCLES SQ_WAIT_INST_LDS, run under kbcheck's GPU lock
(take_gpu + quiet), 5 launches per arm, the counter summed over the kernel; each value is the arm's wave cycles
relative to the arm without hand-off at the same place (1.0 = equal), the readings are the 5 launches.
"""
import csv
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_1 import label, name

META = {"order": "attention__schedule_sync__09_9_moving_work_into_exposed_segments",
        "page": "attention/schedule_sync.md", "statements": [198, 200, 203]}
HERE = Path(__file__).resolve().parent
STEPS = 256


def counters(tmp, hsaco, blocks, arms):
    outdir = Path(tmp) / f"pmc{blocks}"
    cmd = ["rocprofv3", "--pmc", "SQ_WAVE_CYCLES", "SQ_WAIT_INST_LDS", "--kernel-trace", "--output-format", "csv",
           "-d", str(outdir), "-o", "run", "--", sys.executable, str(HERE / "handoff" / "pmc_driver.py"), str(hsaco),
           str(STEPS), str(blocks), *arms]
    with kb.quiet(timeout=120):
        subprocess.run(cmd, check=True, capture_output=True)
    files = list(outdir.rglob("*counter_collection.csv"))
    assert files, "no counter csv"
    vals = defaultdict(lambda: defaultdict(float))  # (kernel, dispatch) -> counter -> sum
    for row in csv.DictReader(open(files[0])):
        k = row["Kernel_Name"]
        if k.startswith("ho_"):
            vals[(k, int(row["Dispatch_Id"]))][row["Counter_Name"]] += float(row["Counter_Value"])
    per = defaultdict(lambda: defaultdict(list))
    for (k, _), c in sorted(vals.items(), key=lambda x: x[0][1]):
        for cn, v in c.items():
            per[k][cn].append(v)
    return per


def run():
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        src.mkdir()
        for f in ("loop.cpp", "gen.py"):
            (src / f).write_text((HERE / "handoff" / f).read_text())
        subprocess.run([sys.executable, str(src / "gen.py")], check=True)
        hsaco = Path(tmp) / "loop.hsaco"
        subprocess.run(["hipcc", "-O3", "--offload-arch=gfx950", "--genco", str(src / "loop.cpp"), "-o", str(hsaco)],
                       check=True, capture_output=True)
        kb.take_gpu()
        groups = {2: [0, 1, 2, 4, 6, 8], 4: [0, 2, 4, 6, 8]}
        for waves in (1, 2):
            arms = [name(d, r) for r, ds in groups.items() for d in ds]
            arms += [name(8, 2, place=1), name(8, 4, place=1), name(0, 2, fence=1), name(8, 2, fence=1)]
            per = counters(tmp, hsaco, 256 * waves, arms)
            for a in arms:
                r = int(a.split("_r")[1][0])
                ref = name(0, r, fence=int(a.endswith("f1")))
                base = sorted(per[ref]["SQ_WAVE_CYCLES"])[len(per[ref]["SQ_WAVE_CYCLES"]) // 2]
                base_lds = sorted(per[ref]["SQ_WAIT_INST_LDS"])[len(per[ref]["SQ_WAIT_INST_LDS"]) // 2]
                place = {"op": "attention_bwd_like_loop", "waves_per_simd": waves, "steps": STEPS, "ring_depth": r,
                         "ruler": "rocprofv3 SQ_WAVE_CYCLES"}
                line = 203 if a.endswith("f1") else 200 if "_p1_" in a else 198
                points.append(kb.value(place, [v / base for v in per[a]["SQ_WAVE_CYCLES"]],
                                       what=f"wave cycles of '{label(a)}' over '{label(ref)}'", unit="ratio",
                                       line=line))
                points.append(kb.value(place, [v / base_lds for v in per[a]["SQ_WAIT_INST_LDS"]],
                                       what=f"SQ_WAIT_INST_LDS of '{label(a)}' over '{label(ref)}'", unit="ratio",
                                       line=line))
    return {"points": points, "finding": "SQ_WAVE_CYCLES of the hand-off arms relative to no hand-off"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"]["waves_per_simd"], p["what"], round(p["median"], 4))
