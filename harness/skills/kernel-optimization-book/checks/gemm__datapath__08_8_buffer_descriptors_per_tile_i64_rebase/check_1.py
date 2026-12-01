"""gemm/datapath.md, section 8 "Buffer descriptors: per-tile i64 rebase, pinned to SGPRs", line 274 (evidence E24):

  "Pin base and `num_records` with `readfirstlane`. A value the divergence analysis cannot prove uniform lands in
   VGPRs, and a descriptor built from VGPRs puts every buffer access behind a readfirstlane waterfall
   (`_readfirstlane_i32`, PR:338-344). (field, E24) On a grouped GEMM, leaving them in VGPRs cost 16% (gate_up) and
   13% (down)."

E24's kernel (a grouped fp8 MoE GEMM of another project, shapes not stated) is not on this machine. The relation is
general (a VGPR descriptor -> waterfall around every buffer_load -> time), so it is measured on aiter's gfx950 FlyDSL
bf16 GEMM (gemm_a16w16_gfx950.py, 256x256x64 tile, 2 stages, 2x4 waves), copied into variants/<mode>/ by
make_variants.py with only the A and B descriptors' num_records changed:
  sgpr     : constant 0xFFFFFFFF (uniform, SGPR descriptor, as delivered)
  vgpr     : the same value + a zero from inline asm `v_mov_b32 $0, 0` (divergent -> VGPR descriptor -> waterfall)
  vgpr_rfl : the divergent value pinned with readfirstlane (the book's fix)
ISA (read once, 4096^3 config): sgpr 3 v_readfirstlane / 16 s_and_saveexec; vgpr 67 / 32; vgpr_rfl 5 / 16; all
246 VGPRs, 16 buffer_load. Axes: tile count against 256 CUs (m, n) and K steps per tile (k).
"""
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__datapath__08_8_buffer_descriptors_per_tile_i64_rebase", "page": "gemm/datapath.md",
        "statements": [274]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SNR_MIN = 40.0
ARMS = {
    "sgpr": "SGPR descriptor (uniform num_records)",
    "vgpr": "VGPR descriptor (divergent num_records, waterfall)",
    "vgpr_rfl": "VGPR value pinned with readfirstlane",
}
# (m, n, k, note); 256x256 tiles
PLACES = [
    (4096, 4096, 4096, "256 tiles = 1 round, 64 K steps"),
    (256, 4096, 4096, "16 tiles, 64 K steps"),
    (512, 1024, 7168, "8 tiles, 112 K steps"),
    (8192, 8192, 8192, "1024 tiles = 4 rounds, 128 K steps"),
    (4096, 8192, 1024, "512 tiles, 16 K steps"),
]


def run():
    points, notes = [], []
    kern = {v: kb.load_dir(os.path.join(HERE, "variants", v)).run for v in ARMS}
    for m, n, k, note in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = f"m={m}"
        snr, runs = {}, {}
        for v, label in ARMS.items():
            acc = kb.accuracy(task, kern[v], case)["out"]
            assert acc.get("snr_db", 0) >= SNR_MIN, (v, m, n, k, acc)
            snr[v] = round(acc["snr_db"], 1)
            runs[label] = kern[v]
        ctl = ARMS["sgpr"] + " (again)"
        if m == 4096 and n == 4096:
            runs[ctl] = kern["sgpr"]
        times = kb.time_kernels(task, case, runs)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "tiles_256x256": (m // 256) * (n // 256)}
        s, g, r = ARMS["sgpr"], ARMS["vgpr"], ARMS["vgpr_rfl"]
        # the statement: the SGPR descriptor (a) is faster than the VGPR one
        points.append(kb.point(place, times[s], times[g], labels=(s, g), claim="a", line=274, snr_db=snr,
                               original=False, note=note))
        # the fix: readfirstlane on the divergent value gives back the SGPR descriptor's time
        points.append(kb.point(place, times[r], times[s], labels=(r, s), line=274, snr_db=snr, note=note))
        if ctl in times:
            points.append(kb.point(place, times[s], times[ctl], labels=(s, ctl), control=True, line=274))
        med = {lab: sorted(t)[len(t) // 2] for lab, t in times.items()}
        notes.append(f"{m}x{n}x{k}: sgpr {med[s]:.1f}, vgpr {med[g]:.1f}, vgpr+rfl {med[r]:.1f} us")
    return {"points": points, "finding": "; ".join(notes)}
