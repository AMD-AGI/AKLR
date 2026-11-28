"""flydsl/debug-flydsl-kernel.md line 100 (section "Start from the symptom", evidence E2):
"| GPU hangs | loop bounds (`step == 0`); on gfx950 a divergent barrier can give stale LDS but does not hang *(field, E2)* |"
E2: a barrier skipped or added under a runtime `if`, 6 arms: 600 of 600 launches completed; half the lanes of each
wave diverging: 0 stale reads; a whole wave running an extra barrier, or whole waves skipping the only one: stale
LDS on every launch; wave-uniform arms with one barrier each: 0 wrong (1024 workgroups x 256 threads).

Functional test, not AKLR's time ruler (the statement is about completion and LDS contents): divbar.py (a FlyDSL
kernel, gpu.barrier() inside runtime `if`s; ISA checked: s_barrier sits inside s_and_saveexec/s_cbranch_execz) is
run per arm and workgroup size in its own process, 100 launches, a 60 s timeout (compile included) as the hang
detector. Readings: launches completed, launches with any stale LDS read, stale reads. Arms "none" (no barrier:
the detector must see the race) and "uniform" (one barrier for all: must read 0) are the controls.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__02_start_from_the_symptom", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [100]}
HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCHES = 100
ARMS = ("none", "uniform", "lane_skip", "lane1_skip", "lane_extra", "wave_extra", "wave_skip", "wave_arms", "wave_loop")
# what E2 says per arm: stale on every launch (True) or never (False); none is the detector's own control
STALE_CLAIMED = {"none": True, "uniform": False, "lane_skip": False, "lane1_skip": False, "lane_extra": False,
                 "wave_extra": True, "wave_skip": True, "wave_arms": False,
                 "wave_loop": None}  # wave_loop: E2 has no such arm (barrier in a loop of wave+1 trips)
THREADS = (256, 128, 1024)  # 4 waves (the evidence's place), 2 waves, 16 waves


def _probe(arm, threads):
    with kb.quiet():
        try:
            proc = subprocess.run([sys.executable, "-I", os.path.join(HERE, "divbar.py"), arm, str(LAUNCHES),
                                   str(threads)], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return {"arm": arm, "launches": LAUNCHES, "completed": None, "hung": True}
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"{arm} {threads}: rc={proc.returncode} {proc.stderr[-2000:]}")
    return {**json.loads(lines[-1]), "hung": False}


def run():
    kb.take_gpu()
    points, rows = [], []
    for threads in THREADS:
        for arm in ARMS:
            r = _probe(arm, threads)
            rows.append({**r, "threads": threads})
            place = {"op": "flydsl_divergent_barrier_probe", "arm": arm, "threads": threads, "waves": threads // 64,
                     "blocks": 1024}
            original = threads == 256 and arm != "lane1_skip" and arm != "none"
            done = 0 if r["hung"] else r["completed"]
            points.append(kb.value(place, [done], what="launches completed of 100", claimed=LAUNCHES,
                                   unit="count", tolerance_pct=0.0, original=original, line=100))
            if not r["hung"]:
                # kbcheck cannot print a claimed 0: an arm E2 calls clean is read as clean launches of 100
                claim = STALE_CLAIMED[arm]
                clean = claim is False
                points.append(kb.value(place, [LAUNCHES - r["launches_with_stale"] if clean
                                               else r["launches_with_stale"]],
                                       what="launches with no stale LDS read, of 100" if clean
                                       else "launches with stale LDS, of 100",
                                       claimed=None if claim is None else LAUNCHES, unit="count",
                                       tolerance_pct=0.0, original=original, line=100,
                                       control=arm in ("none", "uniform")))
                points.append(kb.value(place, [r["stale_reads"]], what="stale LDS reads in 100 launches",
                                       unit="count", original=original, line=100))
    hung = [f"{x['arm']}@{x['threads']}" for x in rows if x["hung"]]
    off = [f"{x['arm']}@{x['threads']}={x['launches_with_stale']}" for x in rows if not x["hung"]
           and STALE_CLAIMED[x["arm"]] is not None and x["launches_with_stale"] != (LAUNCHES if STALE_CLAIMED[x["arm"]] else 0)]
    return {"points": points, "rows": rows,
            "finding": f"hung: {hung or 'none'} of {len(rows)} arm/size cases x {LAUNCHES} launches; "
                       f"stale-launch counts differing from E2's pattern: {off or 'none'}"}
