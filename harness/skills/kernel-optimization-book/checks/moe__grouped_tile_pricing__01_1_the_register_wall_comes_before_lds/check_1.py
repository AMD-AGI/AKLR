"""moe/grouped_tile_pricing.md §1 "The register wall comes before LDS", lines 50-68.

L50 "256×256 is the largest tile that fits, for both large-tile loop designs"
L51 "8 waves, 2 waves per SIMD ... bf16 with a 2×4 wave grid: 128 accumulator VGPRs, 228 VGPRs measured; doubling
     either tile side doubles the accumulators to 256 before any operand." (E1, E2: Turbo grouped GEMMs, not here)
L56 "4 waves, 1 wave per SIMD ... 256×256 is exactly the AGPR file."
L63 "At the wall, anything that lengthens a live range spills." (E4: Turbo MXFP8 NT, spills cost 19-50%)
L68 "Gate on a compile-only ISA dump (20–60 s, E5) ... Do not time a candidate that spills."

The Turbo kernels are not on this machine. The relation is measured on aiter's FlyDSL bf16 GEMM
(gemm_a16w16_gfx950, 'A16': async-DMA LDS ring, 2 stages, m×n wave grid), whose builder takes the tile and the
wave grid: a16/kernel.py. Per configuration a compile-only ISA probe (a16/isa_probe.py, own process, FlyDSL's
IR dump) reads VGPRs, AGPRs, spills, LDS and barriers; then the tile one step past 256×256 (256×320, 320×256:
the largest that still fits LDS, whose epilogue stages the whole C tile) is timed against 256×256 of the same
body, at places on both sides of the 256-CU round boundary.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__01_1_the_register_wall_comes_before_lds",
        "page": "moe/grouped_tile_pricing.md", "statements": [50, 51, 56, 60, 63, 68]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n20480_k7168/48670711f8da2a3d.json"
FLAT = {"use_half_tile_interleaved": False}
CONFIGS = {  # name -> (cfg, waves per SIMD)
    "256x256 2x4 waves flat": (dict(FLAT), 2),
    "256x256 2x4 waves half-tile interleaved": ({"use_half_tile_interleaved": True}, 2),
    "256x320 2x4 waves flat": (dict(FLAT, block_n=320), 2),
    "320x256 2x4 waves flat": (dict(FLAT, block_m=320), 2),
    "256x256 2x2 waves flat": (dict(FLAT, m_waves=2, n_waves=2), 1),
    "256x320 2x2 waves flat": (dict(FLAT, m_waves=2, n_waves=2, block_n=320), 1),
}


def probe(cfg):
    with tempfile.TemporaryDirectory(prefix="kbisa_") as dump:
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=dump, ARCH="gfx950", COMPILE_ONLY="1",
                   KBCHECK_NO_TRACER="1")
        out = subprocess.run([sys.executable, str(HERE / "a16" / "isa_probe.py"), json.dumps(cfg), "4096", "5120",
                              "4096"], env=env, capture_output=True, text=True, timeout=600)
        line = [l for l in out.stdout.splitlines() if l.startswith('{"kernel"')]
        if not line:
            raise RuntimeError(f"ISA probe failed for {cfg}: {out.stderr[-2000:]}")
        return json.loads(line[-1])


def run():
    points, isa = [], {}
    for name, (cfg, wps) in CONFIGS.items():
        r = isa[name] = probe(cfg)
        bm, bn = cfg.get("block_m", 256), cfg.get("block_n", 256)
        place = {"op": "gemm", "dtype": "bf16", "kernel": "aiter A16", "tile": f"{bm}x{bn}",
                 "waves": f"{cfg.get('m_waves', 2)}x{cfg.get('n_waves', 4)}", "waves_per_simd": wps,
                 "hti": cfg["use_half_tile_interleaved"]}
        line = 56 if wps == 1 else 51
        points.append(kb.value(place, [r["vgpr_spill_count"]], what="vgpr_spill_count", unit="registers",
                               line=line, isa=r))
        points.append(kb.value(place, [r["vgpr_count"]], what="vgpr_count (arch + acc)", unit="registers",
                               claimed=228 if (bm, bn, wps) == (256, 256, 2) else None, line=line, isa=r))
        points.append(kb.value(place, [r["wall_s"]], what="compile wall time of a dump build (first call)",
                               unit="s", claimed=40.0, tolerance_pct=50.0, line=68, isa=r))

    mod = kb.load_dir(HERE / "a16")
    runs = {name: mod.make(**cfg) for name, (cfg, _) in CONFIGS.items()}
    flat = "256x256 2x4 waves flat"
    # (m, n, k, spilling arm): tiles of 256x256 against tiles of the spiller, per 256 CUs
    hti = "256x256 2x4 waves half-tile interleaved"
    sp_n, sp_m = "256x320 2x4 waves flat", "320x256 2x4 waves flat"
    w4, w4sp = "256x256 2x2 waves flat", "256x320 2x2 waves flat"
    # (m, n, k, [(arm a, arm b)]); the statement (L63/L68) says the arm without spills (a) is faster.
    # Tiles per 256 CUs: 256x256 / 256x320 / 320x256
    places = [
        (4096, 5120, 4096, [(flat, sp_n), (w4, w4sp), (flat, w4sp), (hti, w4sp)]),  # 320 / 256 / 320: favours 256x320
        (5120, 4096, 4096, [(flat, sp_m), (hti, sp_m)]),                           # 320 / 260 / 256: favours 320x256
        (4096, 4096, 4096, [(flat, sp_n), (flat, sp_m), (w4, w4sp)]),              # 256 / 208 / 208: favours 256x256
        (8192, 8192, 4096, [(flat, sp_n), (flat, sp_m), (w4, w4sp)]),              # 1024 / 832 / 832: many rounds
        (4096, 5120, 1024, [(flat, sp_n), (w4, w4sp)]),                            # short K: 16 K steps per tile
        (2048, 5120, 8192, [(flat, sp_n), (w4, w4sp)]),                            # 160 / 128: under one round
        (10240, 8192, 4096, [(flat, sp_m), (hti, sp_m)]),                          # 1280 / 1040 / 1024: 4 rounds exact for 320x256
    ]
    for m, n, k, pairs in places:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        labels = list(dict.fromkeys(x for pair in pairs for x in pair))
        acc = {lab: kb.accuracy(task, runs[lab], case)["out"]["snr_db"] for lab in labels}
        if min(acc.values()) < 60.0:   # the 256x256 arm reads 87 dB against the baseline at m=4096 n=5120 k=4096
            raise RuntimeError(f"accuracy {acc} at {case}")
        arms = {lab: runs[lab] for lab in labels}
        control = (m, n, k) == places[0][:3]
        if control:
            arms[flat + " (copy)"] = runs[flat]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "kernel": "aiter A16"}
        def name(lab):
            r = isa[lab]
            return f"{lab} ({r['vgpr_count']} regs, spills {r['vgpr_spill_count']})"
        for a, b in pairs:
            points.append(kb.point(place, t[a], t[b], labels=(name(a), name(b)), claim="a", line=63,
                                   snr_db={a: acc[a], b: acc[b]}))
        if control:
            points.append(kb.point(place, t[flat], t[flat + " (copy)"], labels=(flat, flat + " (copy)"),
                                   control=True, line=63))
    s = {k: (v["vgpr_count"], v["agpr_count"], v["vgpr_spill_count"], v["group_segment_fixed_size"], v["scratch_ops"]) for k, v in isa.items()}
    return {"points": points, "finding": f"ISA (vgpr, agpr, spill, lds, static scratch ops) per config: {s}; timings in points"}
