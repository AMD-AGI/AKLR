"""attention/schedule_sync.md §8 "Waits and barriers":

line 167: "Before moving an instruction across a barrier, ask which write-after-read its `s_waitcnt` protects.
  `s_barrier` waits on no counter. (E27) MFMAs moved past a single-slot LDS barrier took the waits that retired the
  previous head's reads with them; an `s_waitcnt lgkmcnt(0)` before the barrier restored it at zero cost."
line 171: "A hand-written `lgkmcnt(0)` right before a barrier is a tax when every read it drains already has a
  consumer before the barrier ... a bare `llvm.amdgcn.s.barrier` gets none on gfx950 ... (E28) +0.54%"

The original kernels (FlyDSL attention backward / gpt-oss D=64 forward) are not on this machine. The relation is
measured on the delivered FlyDSL attention kernel that has an LDS ring with one barrier per step: mla_prefill's
short-sequence causal kernel (short_attn.py, 8 waves, K/V double-buffered by buffer-to-LDS loads). Three arms
differ only in the hot loop's step barrier (each folder holds the delivered short_attn.py, that line edited):
  fenced     the delivered `fx.barrier()` (gpu.barrier: workgroup fences, the backend merges lgkmcnt(0) into the
             step's vmcnt(0) wait)
  bare       `rocdl.s_barrier()`: no LDS drain; the scheduler moves MFMAs and their graded lgkmcnt waits (2 ds_read_
             b64_tr_b16 outstanding) past the barrier
  bare_lgkm  `rocdl.s_waitcnt(lgkmcnt=0)` + `rocdl.s_barrier()`: the hand-written drain (same ISA as fenced)
  bare_sched `rocdl.sched_barrier(0)` + `rocdl.s_barrier()`: line 171's precondition, every read drained has its
             consumer before the barrier (the last graded wait before it is then lgkmcnt(0) by itself)
  drain_v    fenced, plus `s_waitcnt lgkmcnt(0)` after a step's V-fragment reads: one full drain where the compiler
             put graded waits (the general relation of line 183, "graded waits turned into full drains: -5.3%")
Each arm is checked against the baseline (SNR) and the bare arm for bitwise equality with fenced over repeats.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__08_8_waits_and_barriers", "page": "attention/schedule_sync.md",
        "statements": [167, 171, 183]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
# (heads, rows): steps per walk = rows / 64 (2 .. 16); workgroups = heads * rows / 64 (+ cut walks) against 256 CUs
PLACES = [(12, 893), (12, 128), (12, 384), (12, 1024), (48, 1024), (64, 256)]
LABELS = {"fenced": "fenced barrier (backend lgkmcnt(0)), graded V-read waits",
          "bare": "bare s_barrier, no LDS drain (MFMAs + graded waits drift past it)",
          "bare_lgkm": "bare s_barrier + hand-written lgkmcnt(0)",
          "bare_sched": "bare s_barrier after sched_barrier(0): every read consumed before it, no drain",
          "drain_v": "fenced barrier, full lgkmcnt(0) after the V reads instead of graded waits"}
MIN_SNR = 45.0  # the delivered kernel reads 52.97 dB at 893 rows


def run():
    import torch
    points, notes = [], []
    arms = {name: kb.load_dir(HERE / name) for name in LABELS}
    for i, (heads, rows) in enumerate(PLACES):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n_heads": heads}, attrs={"qkv_fp8": False},
                                      workloads=[{"n_q": rows, "n_kv": rows, "n_offsets": 2}]))
        case = task.cases[0]
        for name, k in arms.items():
            snr = kb.accuracy(task, k.run, case)["output"]["snr_db"]
            notes.append(f"h{heads} n{rows} {name} snr {snr:.2f}")
            assert snr >= MIN_SNR, (heads, rows, name, snr)
        # bitwise: the bare arm's output against the fenced arm's, 20 launches on the same inputs
        call = task.kernel_call(case)
        with kb.card():
            arms["fenced"].run(**call); ref = call["output"].clone()
            bad = 0
            for name in ("bare", "bare_sched"):
                for _ in range(10):
                    call["output"].zero_(); arms[name].run(**call); torch.cuda.synchronize()
                    bad += int(not torch.equal(call["output"], ref))
        notes.append(f"h{heads} n{rows} bare/bare_sched != fenced in {bad}/20 launches")
        place = {"op": "mla_prefill_varlen", "n_heads": heads, "n_q": rows, "n_kv": rows, "qkv_fp8": False,
                 "steps_per_walk": -(-rows // 64), "kernel": "short_attn 8-wave double-buffered LDS"}
        runs = {name: k.run for name, k in arms.items()}
        if i == 0:
            runs["fenced_again"] = arms["fenced"].run
        t = kb.time_kernels(task, case, runs)
        if i == 0:
            points.append(kb.point(place, t["fenced"], t["fenced_again"], labels=(LABELS["fenced"], LABELS["fenced"]),
                                   control=True))
        # 171: the hand-written drain at a bare barrier is a tax -> the bare barrier is faster (arm a)
        points.append(kb.point(place, t["bare"], t["bare_lgkm"], labels=(LABELS["bare"], LABELS["bare_lgkm"]),
                               claim="a", line=171))
        # 167: the lgkmcnt(0) before the barrier costs nothing -> tie
        points.append(kb.point(place, t["bare"], t["bare_lgkm"], labels=(LABELS["bare"], LABELS["bare_lgkm"]),
                               claim="tie", line=167))
        # the backend's drain at a fenced barrier against the hand-written one: same ISA, expected tie
        points.append(kb.point(place, t["fenced"], t["bare_lgkm"], labels=(LABELS["fenced"], LABELS["bare_lgkm"]),
                               claim="tie", line=171))
        # 171 with its precondition met: consumers held before the bare barrier, drain absent vs hand-written
        points.append(kb.point(place, t["bare_sched"], t["bare_lgkm"],
                               labels=(LABELS["bare_sched"], LABELS["bare_lgkm"]), claim="a", line=171))
        # 183: graded waits beat a full drain
        points.append(kb.point(place, t["fenced"], t["drain_v"], labels=(LABELS["fenced"], LABELS["drain_v"]),
                               claim="a", line=183))
        points.append(kb.value(place, [float(bad)], what="launches of 20 (10 bare, 10 bare_sched) where the output differs "
                               "bitwise from the fenced one", unit="count", line=167))
    return {"points": points, "notes": notes,
            "finding": "lgkmcnt(0) at the step barrier and a full drain of the V reads, against none and graded waits, in mla_prefill short_attn"}
