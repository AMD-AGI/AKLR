"""moe/grouped_scheduling.md §6 "Persistent grid or one tile per workgroup", line 206 (E48):

"With one workgroup per CU (the usual grouped tile), one tile per workgroup is only partly dynamic ... On MI355X a
workgroup's XCD and its shader engine inside that XCD follow from its blockIdx; only inside that 8-CU engine does
the next tile usually go to the CU that frees first. Random 20-100 us workgroups ran 1.09x a device-wide list
schedule, and 3.0x when the long ones shared blockIdx % 8. A persistent worker fixes the whole assignment at launch."

E48 is a HIP spin probe; so is this check (spin.py beside it). Every workgroup is one wave whose lane 0 spins
len[t] ticks of s_memrealtime; 96 KiB of dynamic LDS holds one workgroup per CU (64 KiB: two). Arms on the same tiles:
  'one tile per workgroup'                     grid T, the hardware dispatcher
  'persistent atomic queue (list schedule)'    grid = CU slots, next tile from an atomic counter: a device-wide list
                                               schedule, as a kernel (E48's 571 us was the schedule's computed length)
  'persistent grid-stride (static)'            grid = CU slots, worker w runs tiles w, w + P, ...
Axes: the length distribution (random, hot tiles on blockIdx % 8 == 0, hot tiles at random positions, uniform),
tile length against the per-tile cost (2-10 us), occupancy (1 or 2 workgroups per CU).
Ruler: kb.time_arms (graph timer), clock task from the GEMM template.
"""
import os
import random
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import spin as sp

META = {"order": "moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr",
        "page": "moe/grouped_scheduling.md", "statements": [206]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
TICK_US = 0.01  # s_memrealtime runs at 100 MHz
N_CU = 256


def lengths(kind, T, seed=1):
    r = random.Random(seed)
    us = {"random 20-100us": lambda t: r.uniform(20, 100),
          "160us on bid%8==0, 20us elsewhere": lambda t: 160.0 if t % 8 == 0 else 20.0,
          "160us on a random 1/8, 20us elsewhere": None,
          "uniform 60us": lambda t: 60.0,
          "random 2-10us": lambda t: r.uniform(2, 10)}[kind]
    if us is None:
        hot = set(r.sample(range(T), T // 8))
        return [int((160.0 if t in hot else 20.0) / TICK_US) for t in range(T)]
    return [int(us(t) / TICK_US) for t in range(T)]


def list_schedule_us(ticks, slots):
    """The computed device-wide list schedule (tiles in order, each to the slot that frees first)."""
    import heapq
    free = [0.0] * slots
    for t in ticks:
        heapq.heappush(free, heapq.heappop(free) + t * TICK_US)
    return max(free)


ORIGINAL = ("random 20-100us", "160us on bid%8==0, 20us elsewhere")  # E48's two patterns
# (distribution, tiles, workgroups per CU)
PLACES = [("random 20-100us", 2048, 1),
          ("160us on bid%8==0, 20us elsewhere", 2048, 1),
          ("160us on a random 1/8, 20us elsewhere", 2048, 1),
          ("uniform 60us", 2048, 1),
          ("random 20-100us", 2048, 2),
          ("random 2-10us", 2048, 1)]


def run():
    import torch
    points = []
    clock = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    s = sp.Spin()
    notes = []
    for kind, T, occ in PLACES:
        ticks = lengths(kind, T)
        slots = N_CU * occ
        lds = 96 * 1024 if occ == 1 else 64 * 1024
        arms = {"one tile per workgroup": s.launcher("one_tile", ticks, lds=lds),
                "persistent atomic queue (list schedule)": s.launcher("queue", ticks, grid=slots, lds=lds),
                "persistent grid-stride (static)": s.launcher("stride", ticks, grid=slots, lds=lds)}
        control = kind == "random 20-100us" and occ == 1
        if control:
            arms["one tile per workgroup (2)"] = s.launcher("one_tile", ticks, lds=lds)
        # the queue's counters must come back to zero after a launch, or a replay would skip tiles
        arms["persistent atomic queue (list schedule)"]()
        torch.cuda.synchronize()
        assert s.ctr[:2].tolist() == [0, 0], s.ctr.tolist()
        t = kb.time_arms(clock, arms)
        assert s.ctr[:2].tolist() == [0, 0], s.ctr.tolist()
        place = {"op": "dispatch_probe_spin", "lengths": kind, "tiles": T, "workgroups_per_cu": occ,
                 "tiles_per_slot": round(T / slots, 2), "lds_kib": lds // 1024}
        computed = list_schedule_us(ticks, slots)
        static = max(sum(ticks[w::slots]) for w in range(slots)) * TICK_US
        notes.append(f"{kind}/{occ}pCU: computed list schedule {computed:.1f}us, computed static {static:.1f}us")
        q, o, st = (t[k] for k in ("persistent atomic queue (list schedule)", "one tile per workgroup",
                                   "persistent grid-stride (static)"))
        points.append(kb.point(place, q, o, labels=("persistent atomic queue (list schedule)", "one tile per workgroup"),
                               claim="a" if "uniform" not in kind else None, original=(kind in ORIGINAL and occ == 1),
                               line=206, computed_list_schedule_us=round(computed, 1)))
        points.append(kb.point(place, st, o, labels=("persistent grid-stride (static)", "one tile per workgroup"),
                               claim="b" if "uniform" not in kind else None, original=False, line=206,
                               computed_static_us=round(static, 1)))
        if control:
            points.append(kb.point(place, t["one tile per workgroup (2)"], o,
                                   labels=("one tile per workgroup (2)", "one tile per workgroup"),
                                   control=True, line=206))
    return {"points": points, "finding": "; ".join(notes)}
