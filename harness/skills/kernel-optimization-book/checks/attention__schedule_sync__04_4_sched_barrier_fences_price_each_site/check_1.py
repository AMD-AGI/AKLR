"""attention/schedule_sync.md §4, line 82 (E7, E8, E47):
"A fence wrapping a real `s_barrier` can be a tax; price it per site. ... relaxing both fences to `0x008` keeps DS
ordering across the rendezvous, but it also merges the two scheduling regions ... (E7) +0.6-0.84% at D=128, ~0 at
D=64. (E8) On another forward, removing both fences +0.61-0.96% ... (E47) In a HIP micro-benchmark `0x008` was slower
in five of eight cells."

The kernels of E7/E8 (FlyDSL dualwave_swp bf16 attention forward, gpt-oss D=64 / D=128 causal) are not on this
machine. The same kernel family is: the delivered FlyDSL dualwave_swp fp8 MLA prefill (qk 192, v 128, 12 heads, no
causal mask). Its main loop ends every phase with `_phase_bar`: waitcnt; sched_barrier(0); s_barrier;
sched_barrier(0) (5 call sites per iteration). Arms, each its own folder beside this file, all loaded with load_dir:
  pf_base        delivered source unchanged (mask 0 both sides)
  pf_bar008      both fences of _phase_bar relaxed to 0x008 (MFMAs may cross)
  pf_bar008_all  the same plus the prologue and persistent-segment barrier fences (every sched_barrier(0)+s_barrier)
  pf_bardel      both fences of _phase_bar deleted (s_barrier alone)
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__04_4_sched_barrier_fences_price_each_site",
        "page": "attention/schedule_sync.md", "statements": [82]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
            "mla_prefill_varlen_lse_prefix_no_causal_n_heads12_qk_head_dim192_v_head_dim128/e3e815430c8593a9.json")
# n_q sets the query tiles (12 heads x n_q/BLOCK_M against 256 CUs), n_kv the loop length per tile
PLACES = [{"n_q": 1024, "n_kv": 66048, "n_offsets": 2},
          {"n_q": 3072, "n_kv": 66048, "n_offsets": 2},
          {"n_q": 7680, "n_kv": 33792, "n_offsets": 2},
          {"n_q": 7680, "n_kv": 66048, "n_offsets": 2},
          {"n_q": 16384, "n_kv": 16384, "n_offsets": 2}]
ARMS = {"pf_bar008": "fences around loop s_barrier relaxed to 0x008",
        "pf_bar008_all": "fences around every s_barrier relaxed to 0x008",
        "pf_bardel": "fences around loop s_barrier deleted"}
BASE = "fences around s_barrier mask 0 (delivered)"


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=PLACES))
    base = kb.load_dir(HERE / "pf_base")
    arms = {name: kb.load_dir(HERE / name) for name in ARMS}
    for case in task.cases:
        ok = {}
        acc0 = kb.accuracy(task, base.run, case)
        for name, k in arms.items():
            acc = kb.accuracy(task, k.run, case)
            # bound: an arm must match the delivered kernel's own SNR against the baseline within 1 dB per output
            good = all(acc[o]["snr_db"] >= min(acc0[o]["snr_db"], 200) - 1.0 for o in acc0)
            ok[name] = good
            notes.append(f"{case} {name} snr " + ",".join(f"{o}={acc[o]['snr_db']:.1f}" for o in acc)
                         + f" (base " + ",".join(f"{o}={acc0[o]['snr_db']:.1f}" for o in acc0) + ")")
        runs = {BASE: base.run, BASE + " (copy)": base.run}
        runs.update({ARMS[n]: arms[n].run for n in arms if ok[n]})
        times = kb.time_kernels(task, case, runs)
        place = {"op": "mla_prefill_varlen_lse", "heads": 12, "qk_head_dim": 192, "v_head_dim": 128,
                 "causal": False, "kernel": "flydsl dualwave_swp fp8"}
        place.update({k: int(v) for k, v in (kv.split("=") for kv in case.split(","))})
        if case == task.cases[1]:
            points.append(kb.point(place, times[BASE], times[BASE + " (copy)"], labels=(BASE, BASE + " (copy)"),
                                   control=True, line=82))
        for n in arms:
            if not ok[n]:
                continue
            points.append(kb.point(place, times[ARMS[n]], times[BASE], labels=(ARMS[n], BASE),
                                   claim="a", original=False, line=82))
    return {"points": points, "notes": notes,
            "finding": "relaxing/deleting the sched_barrier(0) fences around s_barrier in a FlyDSL dualwave_swp "
                       "fp8 attention forward, timed against the delivered mask-0 fences across n_q and n_kv"}
