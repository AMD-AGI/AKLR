"""Book flydsl/debug-flydsl-kernel.md, §6 Hang, "Divergent barrier", line 395 (E2):
"`gpu.barrier()` requires **every** thread in the workgroup to reach it. If a runtime `if` sends some threads down
another path, gfx950 does not deadlock — `s_barrier` is counted per wave, a wave executes it when any of its lanes
does, and waves that have ended are not waited for — but when whole waves skip a barrier or run an extra one, the
waves pair up the wrong barriers and can read stale LDS (field, E2). Hoist the barrier out of the conditional, or
keep it in wave-uniform arms as below."
E2: 6 arms, 600/600 launches completed; half the lanes of each wave diverging: 0 stale; a whole wave running an
extra barrier, or whole waves skipping the only one: stale LDS on every launch; wave-uniform arms: 0 wrong
(1024 workgroups x 256 threads).

Probe kernel div_kernel.py (each thread: global load V, store to its LDS slot, the arm's barrier(s), read the
next wave's same-lane slot, store to out; see its docstring for the arms). Each arm runs in its own process
(probe.py) with a timeout: a hang is a timeout. Points per arm and place: wrong words per launch, launches with
any wrong word (1/0 per launch), launches completed. ISA points (isa_probe.py): s_barrier count per arm and
whether the lane-divergent barrier sits behind s_cbranch_execz (i.e. runs when any lane of the wave is active).
Places: waves per workgroup 2/4/8/16, workgroups 64 (< 256 CUs, one per CU) and 1024, lane split 1/32/63.
Control: the hoisted arm run twice at the original place.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
META = {"order": "flydsl__debug-flydsl-kernel__27_divergent_barrier", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [395]}
LINE = 395
LAUNCHES = 20
TIMEOUT = 240
DESC = {
    "hoisted": "one unconditional barrier",
    "lane_skip": "only barrier under if lane < split (lanes of every wave diverge)",
    "lane_extra": "unconditional barrier + extra one under if lane < split, before the LDS store",
    "wave_extra": "unconditional barrier + extra one under if wave == 0, before the LDS store",
    "wave_skip": "only barrier under if wave != 0 (wave 0 skips it)",
    "wave_skip_half": "only barrier under if wave >= waves/2 (lower half skips)",
    "wave_uniform": "wave-uniform if/else, one barrier per arm (compiler merges them into one)",
    "wave_uniform_kept": "wave-uniform if/else, one barrier per arm, kept in the arms",
    "wave_uniform_mismatch": "wave-uniform if/else, 2 barriers vs 1, mismatch after the only LDS exchange",
    "wave_extra_tail": "unconditional barrier + extra one under if wave == 0 after its last store",
}
LANE_ARMS = ("lane_skip", "lane_extra")
BASE = [{"waves": 4, "blocks": 1024}, {"waves": 2, "blocks": 1024}, {"waves": 8, "blocks": 1024},
        {"waves": 16, "blocks": 1024}, {"waves": 4, "blocks": 64}]


def places_of(arm):
    pl = [dict(p, split=32) for p in BASE]
    if arm in LANE_ARMS:
        pl += [{"waves": 4, "blocks": 1024, "split": 1}, {"waves": 4, "blocks": 1024, "split": 63},
               {"waves": 16, "blocks": 1024, "split": 1}]
    return pl


def probe(arm, places):
    try:
        out = subprocess.run([sys.executable, str(HERE / "probe.py"), arm, str(LAUNCHES), json.dumps(places)],
                             capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, out.stderr[-2000:]
    return json.loads(line[0][7:])


def isa(arm, waves=4, split=32):
    out = subprocess.run([sys.executable, str(HERE / "isa_probe.py"), arm, str(waves), str(split)],
                         capture_output=True, text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if l.startswith("ISA ")]
    assert line, out.stderr[-2000:]
    return json.loads(line[0][4:])


def run():
    kb.take_gpu()
    points = []
    for arm in DESC:
        info = isa(arm)
        place = {"op": "divergent_barrier", "probe": "final ISA", "arm": DESC[arm], "waves": 4}
        points.append(kb.value(place, [float(info["n_barrier"])], unit="count", line=LINE,
                               what="s_barrier instructions in the final ISA"))
        if arm in ("lane_skip", "wave_skip", "wave_uniform_kept"):
            points.append(kb.value(place, [1.0 if info["execz_guard"] else 0.0], unit="flag", line=LINE,
                                   what="barrier guarded by s_cbranch_execz (runs if any lane of the wave is active)"))
    for arm in list(DESC) + ["hoisted#again"]:
        name = arm.split("#")[0]
        pls = places_of(name) if "#" not in arm else [dict(BASE[0], split=32)]
        res = probe(name, pls)
        for i, pl in enumerate(pls):
            place = {"op": "divergent_barrier", "arm": DESC[name], "waves": pl["waves"], "blocks": pl["blocks"],
                     "threads": pl["waves"] * 64}
            if name in LANE_ARMS:
                place["lanes_taking_if"] = pl["split"]
            orig = pl["waves"] == 4 and pl["blocks"] == 1024 and pl["split"] == 32 and name in (
                "hoisted", "lane_skip", "lane_extra", "wave_extra", "wave_skip", "wave_uniform")
            tag = " [control: same arm again]" if "#" in arm else ""
            done = [0.0] * LAUNCHES if res is None else [1.0] * len(res[i])
            points.append(kb.value(place, done, unit="flag", line=LINE, what="launch completed (no hang)" + tag,
                                   claimed=1.0, control="#" in arm, original=orig))
            if res is None:
                continue
            wrong = res[i]
            points.append(kb.value(place, wrong, unit="words", line=LINE,
                                   what=f"wrong (stale) words per launch of {pl['blocks'] * pl['waves'] * 64}" + tag,
                                   control="#" in arm, original=orig))
            points.append(kb.value(place, [1.0 if w > 0 else 0.0 for w in wrong], unit="flag", line=LINE,
                                   what="launch has stale LDS words" + tag, control="#" in arm, original=orig))
    return {"points": points, "finding": "per arm: no hang anywhere; lane-divergent barriers (any split) and wave-"
            "uniform arms 0 stale; a wave skipping, or running an extra barrier before, an LDS exchange: stale"}
