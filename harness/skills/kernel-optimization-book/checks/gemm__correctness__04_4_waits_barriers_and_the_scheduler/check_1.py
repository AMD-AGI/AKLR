"""gemm/correctness.md, section "4. Waits, barriers and the scheduler".

line 115 (E7): "A partial `vmcnt(N)` must count every pool still in flight, not the first one. Two three-deep pools
  of a grouped fp8 GEMM left 8 writes in flight while the wait accounted for 4: a 1-in-30000 race."
line 118 (E5, E25): "A partial `vmcnt` retires in issue order; when a longer in-flight tail races, suspect the count
  or another channel, not the hardware. ... no LDS-DMA load counted as landed by `vmcnt(K)`, K = 0-15, was still in
  flight (E25). ... Prove any partial wait by repetition at the shapes you time."
line 132 (E26, E8): "A side-effecting inline-asm `s_waitcnt vmcnt(0)` keeps earlier loads above it; MFMAs can move
  past it. In hipcc (AMD clang 23) ... builds a next-tile global->LDS prefetch stayed above two such drains and never
  landed on the staged data after them (E26). ..."

The kernels of E5/E7/E8 (Turbo / gpt-oss grouped GEMMs) are not on this machine; probes.hip measures the relations.
dma_order_K: each wave fills 16 LDS slots with a sentinel, issues 16 global_load_lds_dword in slot order (a slot whose
coldmask bit is set reads a fresh line of a 1 GiB buffer, the others a hot 4 KiB one), waits vmcnt(K) and counts
sentinels per slot; all of it inline asm so the compiler adds no wait. Slots 0..15-K are counted as landed (line 118:
must hold 0 sentinels); the K after them are not (they show sentinels: the probe can see a load in flight).
Line 115: two pools, A in slots 0-3 / 8-11 and B in slots 4-7 / 12-15, two stages; consuming stage 0 (slots 0-7)
with stage 1 of both pools in flight needs vmcnt(8) (both pools counted); vmcnt(12) is a wait that counts the
second pool's stage-0 group as slack (one pool's 4 too many), vmcnt(9) one too many.
Line 132: drain_*: 16 MFMAs, a next-tile LDS-DMA prefetch into the LDS the epilogue reuses, two inline-asm drains
`s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier` (with / without a "memory" clobber), then the epilogue stages the MFMA
results there; the final ISA's order of prefetch (P), MFMA (M) and barriers (B) is read, and 200 launches count
prefetched words in the staged tile.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
from _common import child, ruler_control

META = {"order": "gemm__correctness__04_4_waits_barriers_and_the_scheduler", "page": "gemm/correctness.md",
        "statements": [115, 118, 132]}
COLD = {"0001": "oldest load cold, 15 after it hot", "FFFF": "all 16 cold", "8000": "youngest load cold",
        "0000": "all hot", "00F0": "pool B stage 0 cold", "00FF": "stage 0 of both pools cold"}


def arms():
    out = []
    for K in range(16):
        out.append({"K": K, "coldmask": "0001", "blocks": 2048, "iters": 4, "launches": 4, "line": 118})
    for K in (1, 8, 15):
        out.append({"K": K, "coldmask": "FFFF", "blocks": 2048, "iters": 4, "launches": 4, "line": 118})
        out.append({"K": K, "coldmask": "0001", "blocks": 256, "iters": 4, "launches": 4, "line": 118})
    for mask in ("00F0", "00FF", "FFFF"):
        for K in (8, 9, 12):
            out.append({"K": K, "coldmask": mask, "blocks": 2048, "iters": 4, "launches": 4, "line": 115})
    return out


def run():
    res = child("probe.py", {"dma": {"arms": arms()}, "drain": {"blocks": 256, "launches": 200}})
    points = []
    for r in res["dma"]:
        base = {"op": "LDS-DMA vmcnt probe (global_load_lds_dword x16 a wave)", "loads_after_wait_allowed": r["K"],
                "cold_slots": COLD[r["coldmask"]], "workgroups": r["blocks"], "waves_per_workgroup": 4}
        if r["line"] == 118:
            points.append(kb.value({**base, "slots_read": "counted as landed"}, [r["bad_counted_landed"]],
                                   what=f"sentinels in slots counted as landed, of {r['reads_counted_landed']} reads (statement: 0)",
                                   unit="sentinels", line=118, original=r["coldmask"] == "0001" and r["blocks"] == 2048))
            points.append(kb.value({**base, "slots_read": "not counted (sensitivity)"}, [r["bad_not_counted"]],
                                   what=f"sentinels in slots the wait leaves in flight, of {r['reads_not_counted']} reads",
                                   unit="sentinels", line=118))
        else:
            need = sum(r["bad_per_slot"][:8])
            name = {8: "vmcnt(8): both pools' stage 1 counted", 9: "vmcnt(9): one load too many",
                    12: "vmcnt(12): one pool's group counted as slack"}[r["K"]]
            points.append(kb.value({**base, "wait": name, "slots_read": "stage 0 of both pools (slots 0-7)"}, [need],
                                   what=f"sentinels in stage 0, of {r['reads_per_slot'] * 8} reads (statement: 0 only when every pool is counted)",
                                   unit="sentinels", line=115))
    for r in res["drain"]:
        place = {"op": "inline-asm drain probe (MFMA x16, LDS-DMA prefetch, 2 drains, LDS epilogue)",
                 "compiler": "hipcc (AMD clang 23) " + r["opt"], "memory_clobber": r["variant"] == "drain_clobber"}
        points.append(kb.value({**place, "isa": r["isa_order"]}, [r["prefetch_below_first_drain"]],
                               what="prefetch DMAs below the first drain in the final ISA (statement: 0)", unit="instructions",
                               line=132, original=True))
        points.append(kb.value({**place, "isa": r["isa_order"]}, [r["mfma_below_first_drain"]],
                               what=f"MFMAs (of {r['mfma']}) below the first drain in the final ISA (statement: some can)",
                               unit="instructions", line=132, original=True))
        points.append(kb.value(place, [r["prefetched_words_in_staged_tile"]],
                               what=f"prefetched words in the staged tile over {r['launches']} launches x 256 workgroups (statement: 0)",
                               unit="words", line=132, original=True))
    points.append(ruler_control(118))
    bad = sum(r["bad_counted_landed"] for r in res["dma"] if r["line"] == 118)
    seen = sum(r["bad_not_counted"] for r in res["dma"] if r["line"] == 118)
    pools = {(r["coldmask"], r["K"]): sum(r["bad_per_slot"][:8]) for r in res["dma"] if r["line"] == 115}
    return {"points": points, "log": res["log"],
            "finding": f"vmcnt(K): {bad} sentinels in slots counted as landed (K 0-15), {seen} in slots left in flight; "
                       f"two pools, stage-0 sentinels by (cold, wait): {pools}; drains: "
                       + "; ".join(f"{r['opt']} {r['variant']} {r['isa_order']} words {r['prefetched_words_in_staged_tile']}" for r in res["drain"])}
